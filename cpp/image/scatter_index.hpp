#pragma once

// Stable, sequential selection of particle images for centre-sampled SPH slabs.
#include <pybind11/numpy.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <vector>

#ifdef _MSC_VER
#include <intrin.h>
#endif

namespace image {

namespace py = pybind11;

class ScatterIndex {
    // Borrow only during construction. Read unaligned, negative and zero
    // strides without converting an arbitrarily large logical input.
    struct Rows {
        const char* data;
        py::ssize_t stride;
        std::size_t size;

        explicit Rows(const py::array& array) {
            if (!py::array_t<py::ssize_t, 0>::check_(array))
                throw py::type_error("SPH row arrays must have native np.intp dtype");
            if (array.ndim() != 1) throw py::value_error("SPH row arrays must be one-dimensional");
            const auto last = array.shape(0) - 1;
            stride = array.strides(0);
            if (last > 0 && (stride > std::numeric_limits<py::ssize_t>::max() / last ||
                             stride < std::numeric_limits<py::ssize_t>::min() / last))
                throw std::overflow_error("SPH row stride exceeds the index range");
            data = static_cast<const char*>(array.data());
            size = static_cast<std::size_t>(array.shape(0));
        }

        py::ssize_t operator[](std::size_t i) const {
            py::ssize_t value;
            std::memcpy(&value, data + static_cast<py::ssize_t>(i) * stride, sizeof(value));
            return value;
        }
    };

    // Two buckets per slab, exits before entries. The final offset is a
    // sentinel, so images that reach the grid end need no exit event.
    std::vector<std::uint32_t> offsets_, events_;
    std::vector<std::uint64_t> active_;
    std::size_t bucket_ = 0;
    std::size_t count_ = 0;

    static unsigned lowest_bit(std::uint64_t word) {
        // C++17 has no std::countr_zero. The caller only passes nonzero words.
#if defined(_MSC_VER) && (defined(_M_X64) || defined(_M_ARM64))
        unsigned long bit;
        _BitScanForward64(&bit, word);
        return static_cast<unsigned>(bit);
#elif defined(__GNUC__) || defined(__clang__)
        return static_cast<unsigned>(__builtin_ctzll(word));
#else
        unsigned bit = 0;
        while ((word & 1) == 0) {
            word >>= 1;
            ++bit;
        }
        return bit;
#endif
    }

public:
    ScatterIndex(const py::array& first, const py::array& stop, const py::array& slab_stops) {
        const Rows low(first), high(stop), ends(slab_stops);
        const auto n = low.size, slabs = ends.size;
        if (n != high.size) throw py::value_error("SPH first and stop must have equal lengths");
        if (slabs == 0) throw py::value_error("SPH requires at least one slab");

        // Budget two uint32 events and two temporary bucket IDs per image,
        // two uint32 offsets and one intp boundary per slab, a sentinel and
        // the active bits. The temporary IDs are gone before next() allocates
        // up to n intp ordinals. The initial guards also bound 2*n and 2*slabs
        // well inside uint32, and keep the byte arithmetic safe on 32-bit hosts.
        constexpr std::size_t limit = 512u * 1024 * 1024;
        if (n > limit / 16 || slabs > limit / 16 || 16 * (n + slabs) + 4 + 8 * ((n + 63) / 64) > limit)
            throw std::overflow_error("SPH slab index workspace exceeds 512 MiB");

        py::gil_scoped_release release;
        std::vector<py::ssize_t> boundaries(slabs);
        py::ssize_t rows = 0;
        for (std::size_t i = 0; i < slabs; ++i) {
            const auto end = ends[i];
            if (end <= rows) throw py::value_error("SPH slab stops must be positive and strictly increasing");
            boundaries[i] = rows = end;
        }

        struct Span {
            std::uint32_t enter, leave;
        };
        const auto sentinel = static_cast<std::uint32_t>(2 * slabs);
        offsets_.resize(sentinel + 1);
        std::vector<Span> spans;
        spans.reserve(n);
        for (std::size_t i = 0; i < n; ++i) {
            const auto a = low[i], b = high[i];
            if (a < 0 || b < a || b > rows) throw py::value_error("Invalid clipped SPH row interval");
            if (a == b) {
                spans.push_back({sentinel, sentinel});
                continue;
            }
            // A slab intersects [a, b) when its end exceeds a and its start
            // precedes b. For one-row slabs the row numbers are already IDs.
            auto begin = a, end = b;
            if (rows != static_cast<py::ssize_t>(slabs)) {
                const auto start = std::upper_bound(boundaries.begin(), boundaries.end(), a);
                begin = start - boundaries.begin();
                end = std::lower_bound(start, boundaries.end(), b) - boundaries.begin() + 1;
            }
            const auto enter = static_cast<std::uint32_t>(2 * begin + 1);
            const auto leave = static_cast<std::uint32_t>(2 * end);
            spans.push_back({enter, leave});
            ++offsets_[enter];
            if (leave != sentinel) ++offsets_[leave];
        }

        // Prefix sums give bucket ends. Filling backwards turns these same
        // offsets into bucket starts. Only the bitset determines output order.
        for (std::size_t k = 1; k < offsets_.size(); ++k) offsets_[k] += offsets_[k - 1];
        events_.resize(offsets_.back());
        for (std::uint32_t i = 0; i < n; ++i) {
            const auto [enter, leave] = spans[i];
            if (enter != sentinel) events_[--offsets_[enter]] = i;
            if (leave != sentinel) events_[--offsets_[leave]] = i;
        }
        active_.resize((n + 63) / 64);
    }

    py::array_t<py::ssize_t> next() {
        if (bucket_ == offsets_.size() - 1) throw py::stop_iteration();
        const auto begin = offsets_[bucket_], middle = offsets_[bucket_ + 1], end = offsets_[bucket_ + 2];
        const auto size = count_ - (middle - begin) + (end - middle);
        // Allocate before advancing so an allocation failure cannot skip a slab.
        py::array_t<py::ssize_t> result(static_cast<py::ssize_t>(size));
        auto* out = result.mutable_data();
        for (auto k = begin; k < end; ++k) {
            // Each image enters and exits at most once, in different slabs.
            const auto i = events_[k];
            active_[i / 64] ^= std::uint64_t{1} << (i % 64);
        }
        bucket_ += 2;
        count_ = size;
        if (size == 0) return result;
        for (std::size_t i = 0; i < active_.size(); ++i) {
            for (auto word = active_[i]; word; word &= word - 1)
                *out++ = static_cast<py::ssize_t>(64 * i + lowest_bit(word));
        }
        return result;
    }
};

inline void register_scatter_index(py::module_& m) {
    py::class_<ScatterIndex>(m, "ScatterIndex")
        .def(py::init<const py::array&, const py::array&, const py::array&>(),
             py::arg("first").noconvert(), py::arg("stop").noconvert(), py::arg("slab_stops").noconvert())
        .def("next", &ScatterIndex::next, "Return ordered image ordinals for the next SPH slab.");
}

}  // namespace image
