// Apply sparse interpolation stencils and their volume-weighted transpose.
#include "measurements/kernels.hpp"

#include <pybind11/numpy.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace py = pybind11;

namespace measurements {
namespace {

using Index = py::ssize_t;
using Indices = py::array_t<Index, py::array::c_style>;
using Values = py::array_t<double, py::array::c_style>;

void check_vector(const py::array& a) {
    if (a.ndim() != 1 || !a.attr("flags").attr("aligned").cast<bool>() ||
        !a.dtype().attr("isnative").cast<bool>())
        throw py::value_error("Expected an aligned native vector.");
}

Index check_stencil(const Indices& offsets, const Indices& ids, const Values& weights, Index sites) {
    check_vector(offsets);
    check_vector(ids);
    check_vector(weights);
    const Index rows = offsets.size() - 1;
    if (rows < 0 || ids.size() != weights.size() || offsets.data()[0] != 0 ||
        offsets.data()[rows] != ids.size() || sites < 0 ||
        sites > std::numeric_limits<Index>::max() / static_cast<Index>(sizeof(double)))
        throw py::value_error("Invalid interpolation stencil shape.");
    const auto *ptr = offsets.data(), *index = ids.data();
    const auto *w = weights.data();
    const Index size = ids.size();
    {
        py::gil_scoped_release release;
        for (Index i = 0; i < rows; ++i)
            if (ptr[i] > ptr[i + 1])
                throw py::value_error("Interpolation offsets must be nondecreasing.");
        for (Index j = 0; j < size; ++j)
            if (index[j] < 0 || index[j] >= sites || w[j] < 0 || !std::isfinite(w[j]))
                throw py::value_error("Invalid site index or interpolation weight.");
    }
    return rows;
}

struct Sample {
    double sum = 0., correction = 0., scale = -1.;
    bool valid = true;

    void add(double weight, double v) {
        if (!std::isfinite(v)) {
            valid = false;
            return;
        }
        scale = std::max(scale, std::abs(v));
        const double term = weight * v;
        const double next = sum + term;
        correction += std::abs(sum) >= std::abs(term) ? (sum - next) + term : (term - next) + sum;
        sum = next;
    }

    double finish(Index begin, Index end, const Index* ids, const double* w, const double* field) const {
        if (!valid || scale < 0.) return std::numeric_limits<double>::quiet_NaN();
        if (std::isfinite(sum + correction)) return sum + correction;

        // A rounded partition of unity can overflow on a field close to DBL_MAX.
        // Replay just this row in units of its largest contributing value.
        double scaled = 0., total = 0.;
        for (Index j = begin; j < end; ++j) {
            if (w[j] == 0.) continue;
            scaled += w[j] * (field[ids[j]] / scale);
            total += w[j];
        }
        if (std::abs(total - 1.) <= 64 * std::numeric_limits<double>::epsilon())
            scaled = std::clamp(scaled, -1., 1.);
        return scaled * scale;
    }
};

py::array_t<double> sample(const Indices& offsets, const Indices& ids, const Values& weights,
                           const Values& values) {
    check_vector(values);
    const Index rows = check_stencil(offsets, ids, weights, values.size());
    py::array_t<double> output(rows);
    const auto *ptr = offsets.data(), *index = ids.data();
    const auto *w = weights.data(), *field = values.data();
    auto *out = output.mutable_data();
    {
        py::gil_scoped_release release;
        #pragma omp parallel for if(rows >= 8192) schedule(static)
        for (Index i = 0; i < rows; ++i) {
            Sample s;
            for (Index j = ptr[i]; j < ptr[i + 1]; ++j)
                if (w[j] > 0.) s.add(w[j], field[index[j]]);
            out[i] = s.finish(ptr[i], ptr[i + 1], index, w, field);
        }
    }
    return output;
}

py::array_t<double> sample_many(const Indices& offsets, const Indices& ids, const Values& weights,
                               const py::tuple& values) {
    // The tuple retains the separate column owners until every worker returns.
    const Index count = static_cast<Index>(values.size());
    if (!count) throw py::value_error("Supply at least one interpolation field.");
    std::vector<const double*> fields;
    fields.reserve(count);
    Index sites = -1;
    for (const auto item : values) {
        if (!Values::check_(item)) throw py::value_error("Supply contiguous float64 fields.");
        const auto field = py::reinterpret_borrow<Values>(item);
        check_vector(field);
        if (sites >= 0 && field.size() != sites)
            throw py::value_error("Supply one value per site in every field.");
        sites = field.size();
        fields.push_back(field.data());
    }
    const Index rows = check_stencil(offsets, ids, weights, sites);
    if (rows > std::numeric_limits<Index>::max() / static_cast<Index>(sizeof(double)) / count)
        throw py::value_error("The interpolation output is too large.");
    py::array_t<double> output({count, rows});
    const auto *ptr = offsets.data(), *index = ids.data();
    const auto *w = weights.data();
    auto *out = output.mutable_data();
    int threads = 1;
#ifdef _OPENMP
    if (rows >= 1024 && count * rows >= 8192)
        threads = static_cast<int>(std::min<Index>(omp_get_max_threads(), count * rows / 4096));
#endif
    // Allocate before entering OpenMP. A row's fields have independent errors
    // and missing-value flags, but share each site lookup and weight.
    std::vector<std::vector<Sample>> workspace(threads, std::vector<Sample>(count));
    {
        py::gil_scoped_release release;
        #pragma omp parallel for if(threads > 1) num_threads(threads) schedule(static)
        for (Index i = 0; i < rows; ++i) {
            int id = 0;
#ifdef _OPENMP
            id = omp_get_thread_num();
#endif
            auto& sums = workspace[id];
            std::fill(sums.begin(), sums.end(), Sample{});
            for (Index j = ptr[i]; j < ptr[i + 1]; ++j) {
                const double weight = w[j];
                if (weight == 0.) continue;
                const Index site = index[j];
                for (Index k = 0; k < count; ++k)
                    sums[k].add(weight, fields[k][site]);
            }
            for (Index k = 0; k < count; ++k)
                out[k * rows + i] = sums[k].finish(ptr[i], ptr[i + 1], index, w, fields[k]);
        }
    }
    return output;
}

Index check_support(const Indices& offsets, const Indices& ids, const Values& weights,
                    const Values& volumes, Index sites) {
    check_vector(volumes);
    const Index rows = check_stencil(offsets, ids, weights, sites);
    if (volumes.size() != rows)
        throw py::value_error("Supply one voxel volume per interpolation row.");
    return rows;
}

// Serial scatter preserves the same order for every batch size, including
// repeated images of a site. Carry the Kahan correction across calls.
void scatter(const Indices& offsets, const Indices& ids, const Values& weights, const Values& volumes,
             Index rows, double* out, double* correction) {
    const auto *ptr = offsets.data(), *index = ids.data();
    const auto *w = weights.data(), *dv = volumes.data();
    py::gil_scoped_release release;
    for (Index i = 0; i < rows; ++i)
        if (!std::isfinite(dv[i]) || dv[i] <= 0.)
            throw py::value_error("Voxel volumes must be finite and positive.");
    for (Index i = 0; i < rows; ++i) {
        for (Index j = ptr[i]; j < ptr[i + 1]; ++j) {
            const Index id = index[j];
            const double term = w[j] * dv[i] - correction[id];
            const double next = out[id] + term;
            if (!std::isfinite(next))
                throw py::value_error("Non-finite interpolation support volume.");
            correction[id] = (next - out[id]) - term;
            out[id] = next;
        }
    }
}

bool overlaps(const py::array& a, const py::array& b) {
    if (!a.size() || !b.size()) return false;
    const auto x = reinterpret_cast<std::uintptr_t>(a.data());
    const auto y = reinterpret_cast<std::uintptr_t>(b.data());
    return x <= y ? y - x < static_cast<std::uintptr_t>(a.nbytes())
                  : x - y < static_cast<std::uintptr_t>(b.nbytes());
}

void accumulate(const Indices& offsets, const Indices& ids, const Values& weights, const Values& volumes,
                Values norm, Values correction) {
    check_vector(norm);
    check_vector(correction);
    if (norm.size() != correction.size() || !norm.writeable() || !correction.writeable())
        throw py::value_error("Supply two writable interpolation vectors of equal size.");
    const Index rows = check_support(offsets, ids, weights, volumes, norm.size());
    if (overlaps(norm, correction))
        throw py::value_error("Interpolation accumulators must not overlap each other.");
    for (const auto* a : {&norm, &correction}) {
        if (overlaps(*a, offsets) || overlaps(*a, ids) || overlaps(*a, weights) || overlaps(*a, volumes))
            throw py::value_error("Interpolation accumulators must not overlap inputs.");
    }
    scatter(offsets, ids, weights, volumes, rows, norm.mutable_data(), correction.mutable_data());
}

py::array_t<double> support(const Indices& offsets, const Indices& ids, const Values& weights,
                            const Values& volumes, Index sites) {
    const Index rows = check_support(offsets, ids, weights, volumes, sites);
    py::array_t<double> output(sites);
    auto* out = output.mutable_data();
    std::vector<double> correction;
    {
        py::gil_scoped_release release;
        std::fill_n(out, sites, 0.);
        correction.resize(sites, 0.);
    }
    scatter(offsets, ids, weights, volumes, rows, out, correction.data());
    return output;
}

}  // namespace

void register_interpolation(py::module_& m) {
    m.def("viz_sample_weights", &sample, "Apply a checked sparse interpolation stencil.",
          py::arg("offsets").noconvert(), py::arg("ids").noconvert(),
          py::arg("weights").noconvert(), py::arg("values").noconvert());
    m.def("viz_sample_weights_many", &sample_many, "Apply shared rows to a tuple of site fields.",
          py::arg("offsets").noconvert(), py::arg("ids").noconvert(),
          py::arg("weights").noconvert(), py::arg("values").noconvert());
    m.def("viz_accumulate_support", &accumulate, "Update support volumes and their Kahan corrections.",
          py::arg("offsets").noconvert(), py::arg("ids").noconvert(), py::arg("weights").noconvert(),
          py::arg("dv").noconvert(), py::arg("norm").noconvert(), py::arg("correction").noconvert());
    m.def("viz_weight_support", &support, "Accumulate per-site support volumes over a batch.",
          py::arg("offsets").noconvert(), py::arg("ids").noconvert(),
          py::arg("weights").noconvert(), py::arg("voxel_volumes").noconvert(),
          py::arg("n_sites").noconvert());
}

}  // namespace measurements
