// Particle-to-cell scattering: the loop of pynbody's `_render.render_image`, except
// that instead of accumulating a kernel-weighted scalar into the cell it records
// the pair — which cell, with what weighted value.  The reduction (a weighted
// quantile, say) then happens in Python, where the definitions live.
//
// NumPy reference: calculate/bins/_sph/scatter.py and kernels/grids.py.

#include "image/scatter.hpp"
#include "image/scatter_index.hpp"

#include <pybind11/numpy.h>
#include <pybind11/stl.h>

#ifdef _OPENMP
#include <omp.h>
#endif

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <vector>

namespace image {

namespace py = pybind11;

namespace {

// Keep each input or its compatibility conversion until the parallel fill joins.
// Signed byte strides cover reversed/broadcast inputs. A scalar memcpy is safe
// even for unaligned arrays and compiles to a load on common platforms.
struct Samples {
    py::array owner;
    const char* data;
    py::ssize_t row_stride, column_stride;
    bool single;

    explicit Samples(const py::array& a)
        : owner(a), single(py::array_t<float, 0>::check_(a)) {
        if (!single && !py::array_t<double, 0>::check_(a))
            owner = py::array_t<double>(a);
        data = static_cast<const char*>(owner.data());
        row_stride = owner.strides(0);
        column_stride = owner.ndim() == 2 ? owner.strides(1) : 0;
    }

    double operator()(py::ssize_t row, py::ssize_t column = 0) const {
        const auto* p = data + row * row_stride + column * column_stride;
        if (single) {
            float x;
            std::memcpy(&x, p, sizeof(x));
            return static_cast<double>(x);
        }
        double x;
        std::memcpy(&x, p, sizeof(x));
        return x;
    }
};

// Match the NumPy sequence of rounded operations at table boundaries.
inline double table_index(double squared, double h, double size) {
    const double scaled = std::sqrt(squared) / h;
    return scaled * scaled / 4.0 * size;
}

inline double square(double d) {
    const volatile double result = d * d;
    return result;
}

struct Ranges {
    long low[3];
    long high[3];
    std::size_t size;
};

// A finite kernel can reach more than LONG_MAX cells in either direction.
// Return the exact integer endpoint even if its double representation rounds up.
long clipped_index(double edge, long begin, long end) {
    if (edge <= static_cast<double>(begin)) return begin;
    if (edge >= static_cast<double>(end)) return end;
    if (std::isnan(edge)) throw py::value_error("Undefined SPH cell boundary");
    return static_cast<long>(edge);
}

// Each output is a NumPy vector of eight-byte entries.
constexpr std::size_t max_pairs = std::numeric_limits<py::ssize_t>::max() / sizeof(double);

// The cell range one particle reaches, clipped to the grid (and, in the first
// axis, to the slab being built).  Mirrors the Python `_scatter`.
Ranges ranges_of(const Samples& position, const Samples& support, py::ssize_t row, std::size_t dims,
                 const std::vector<double>& origins, const std::vector<double>& widths,
                 const std::vector<long>& counts, long low_row, long high_row) {
    Ranges r{};
    r.size = 1;
    const double reach = support(row);
    for (std::size_t axis = 0; axis < dims; ++axis) {
        const double coordinate = position(row, axis);
        const double low = std::floor((coordinate - reach - origins[axis]) / widths[axis]);
        const double high = std::ceil((coordinate + reach - origins[axis]) / widths[axis]);
        const long floor_bound = axis == 0 ? low_row : 0;
        const long ceil_bound = axis == 0 ? high_row : counts[axis];
        r.low[axis] = clipped_index(low, floor_bound, ceil_bound);
        r.high[axis] = clipped_index(high, floor_bound, ceil_bound);
        if (r.high[axis] <= r.low[axis]) {
            r.size = 0;
            return r;
        }
    }
    // Check the product only once all axes intersect the slab.
    for (std::size_t axis = 0; axis < dims; ++axis) {
        const auto span = static_cast<std::size_t>(r.high[axis] - r.low[axis]);
        if (r.size > max_pairs / span) throw std::overflow_error("Too many SPH pairs for a NumPy array");
        r.size *= span;
    }
    return r;
}

}  // namespace

// (cell, value, weight) for every particle-cell pair inside one slab.  `cell` is
// local to the slab (row 0 is `low_row`); the entries come out grouped by row,
// which lets a threaded fill write disjoint slices without a lock.  The kernel is
// pynbody's own lookup table, indexed exactly as its renderer indexes it — the
// table is passed in so the definition stays on the Python side.
py::tuple scatter_pairs(const py::array& position, const py::array& smoothing, const py::array& support,
                        const py::array& value, const py::array& extra, const py::array& table,
                        int h_power, double measure,
                        const std::vector<double>& origins, const std::vector<double>& widths,
                        const std::vector<long>& counts, const std::vector<std::int64_t>& strides, long low_row,
                        long high_row, int threads) {
    if (position.ndim() != 2)
        throw py::value_error("position must be (rows, dims)");
    const std::size_t rows = (std::size_t)position.shape(0);
    const std::size_t dims = (std::size_t)position.shape(1);
    if (dims < 2 || dims > 3) throw py::value_error("scatter_pairs handles 2 or 3 dimensions");
    if (smoothing.ndim() != 1 || support.ndim() != 1 ||
        (std::size_t)smoothing.shape(0) != rows || (std::size_t)support.shape(0) != rows)
        throw py::value_error("smoothing and support must have one entry per row");
    if (value.ndim() != 1 || extra.ndim() != 1 ||
        (std::size_t)value.shape(0) != rows || (std::size_t)extra.shape(0) != rows)
        throw py::value_error("value and extra must have one entry per row");
    if (table.ndim() != 1 || h_power < 1)
        throw py::value_error("table must be one-dimensional and h_power positive");
    if (origins.size() != dims || widths.size() != dims || counts.size() != dims || strides.size() != dims)
        throw py::value_error("origins, widths, counts and strides must have one entry per dimension");
    if (low_row < 0 || high_row < low_row || high_row > counts[0])
        throw py::value_error("Invalid SPH row slab");
    std::int64_t remaining = std::numeric_limits<std::int64_t>::max();
    for (std::size_t axis = 0; axis < dims; ++axis) {
        const long extent = axis == 0 ? high_row - low_row : counts[axis];
        if (extent < 0 || strides[axis] < 0 || !std::isfinite(origins[axis]) ||
            !(widths[axis] > 0.0 && std::isfinite(widths[axis])))
            throw py::value_error("Invalid SPH grid geometry");
        if (extent < 2) continue;
        if (strides[axis] > remaining / (extent - 1))
            throw std::overflow_error("SPH cell index exceeds int64");
        remaining -= (extent - 1) * strides[axis];
    }

    const Samples pos(position), reach(support), smoothing_data(smoothing);
    const Samples value_data(value), extra_data(extra), table_data(table);
    const std::size_t table_size = (std::size_t)table.shape(0);

    std::vector<Ranges> ranges(rows);
    std::vector<std::size_t> offsets(rows + 1, 0);
    for (std::size_t row = 0; row < rows; ++row) {
        ranges[row] = ranges_of(pos, reach, row, dims, origins, widths, counts, low_row, high_row);
        if (ranges[row].size > max_pairs - offsets[row])
            throw std::overflow_error("Too many SPH pairs for a NumPy array");
        offsets[row + 1] = offsets[row] + ranges[row].size;
    }
    const std::size_t total = offsets[rows];

    py::array_t<std::int64_t> cell(total);
    py::array_t<double> weights(total);
    py::array_t<double> values(total);
    std::int64_t* cell_data = cell.mutable_data();
    double* weight_data = weights.mutable_data();
    double* value_out = values.mutable_data();

#pragma omp parallel for num_threads(threads > 0 ? threads : omp_get_max_threads()) schedule(static)
    for (std::int64_t row = 0; row < (std::int64_t)rows; ++row) {
        const Ranges& r = ranges[row];
        if (r.size == 0) continue;
        const double h = smoothing_data(row);
        const double sample = value_data(row), factor = extra_data(row);
        const double centre_pos[3] = {pos(row, 0), pos(row, 1), dims == 3 ? pos(row, 2) : 0.0};
        const double normalization = std::pow(h, (double)h_power);
        std::size_t at = offsets[row];
        long index[3] = {0, 0, 0};
        for (std::size_t entry = 0; entry < r.size; ++entry) {
            std::int64_t flat = 0;
            double squared = 0.0;
            for (std::size_t axis = dims; axis-- > 0;) {
                const long j = r.low[axis] + index[axis];
                const double centre = origins[axis] + ((double)j + 0.5) * widths[axis];
                const double delta = centre - centre_pos[axis];
                squared += square(delta);
                flat += (axis == 0 ? j - low_row : j) * strides[axis];
            }
            const double index_f = table_index(squared, h, static_cast<double>(table_size));
            const double kernel_value = index_f >= 0.0 && index_f < (double)table_size
                ? table_data(static_cast<py::ssize_t>(index_f)) / normalization : 0.0;
            cell_data[at] = flat;
            value_out[at] = sample;
            weight_data[at] = kernel_value * measure * factor;
            ++at;
            for (std::size_t axis = dims; axis-- > 0;) {  // last axis varies fastest
                if (++index[axis] < r.high[axis] - r.low[axis]) break;
                index[axis] = 0;
            }
        }
    }
    return py::make_tuple(cell, values, weights);
}

#include "image/scatter_sums.hpp"

void register_scatter(py::module_& m) {
    register_scatter_index(m);
    register_scatter_sums(m);
    m.def("scatter_pairs", &scatter_pairs, py::arg("position"), py::arg("smoothing"), py::arg("support"),
          py::arg("value"), py::arg("extra"), py::arg("table"), py::arg("h_power"), py::arg("measure"),
          py::arg("origins"), py::arg("widths"), py::arg("counts"), py::arg("strides"), py::arg("low_row"),
          py::arg("high_row"), py::arg("threads") = 0,
          "Every (cell, value, weight) particle-cell pair inside one slab of rows.");
}

}  // namespace image
