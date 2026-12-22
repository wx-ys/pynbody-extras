// Apply sparse interpolation stencils and their volume-weighted transpose.
#include "measurements/kernels.hpp"

#include <pybind11/numpy.h>
#include <algorithm>
#include <cmath>
#include <limits>
#include <vector>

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

// The caller holds all four owners until the synchronous operation returns.
Index check_stencil(const Indices& offsets, const Indices& ids, const Values& weights,
                    const Values& data, Index sites) {
    check_vector(offsets);
    check_vector(ids);
    check_vector(weights);
    check_vector(data);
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

double sample_row(Index begin, Index end, const Index* ids, const double* w, const double* field) {
    constexpr double nan = std::numeric_limits<double>::quiet_NaN();
    double sum = 0., correction = 0., scale = 0.;
    bool supported = false;
    for (Index j = begin; j < end; ++j) {
        if (w[j] == 0.) continue;
        const double v = field[ids[j]];
        if (!std::isfinite(v)) return nan;
        supported = true;
        scale = std::max(scale, std::abs(v));
        const double term = w[j] * v;
        const double next = sum + term;
        correction += std::abs(sum) >= std::abs(term) ? (sum - next) + term : (term - next) + sum;
        sum = next;
    }
    if (!supported) return nan;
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

py::array_t<double> sample(const Indices& offsets, const Indices& ids, const Values& weights,
                           const Values& values) {
    const Index rows = check_stencil(offsets, ids, weights, values, values.size());
    py::array_t<double> output(rows);
    const auto *ptr = offsets.data(), *index = ids.data();
    const auto *w = weights.data(), *field = values.data();
    auto *out = output.mutable_data();
    {
        py::gil_scoped_release release;
        #pragma omp parallel for if(rows >= 8192) schedule(static)
        for (Index i = 0; i < rows; ++i)
            out[i] = sample_row(ptr[i], ptr[i + 1], index, w, field);
    }
    return output;
}

py::array_t<double> support(const Indices& offsets, const Indices& ids, const Values& weights,
                            const Values& volumes, Index sites) {
    const Index rows = check_stencil(offsets, ids, weights, volumes, sites);
    if (volumes.size() != rows)
        throw py::value_error("Supply one voxel volume per interpolation row.");
    py::array_t<double> output(sites);
    const auto *ptr = offsets.data(), *index = ids.data();
    const auto *w = weights.data(), *dv = volumes.data();
    auto *out = output.mutable_data();
    {
        py::gil_scoped_release release;
        // Serial scatter keeps a deterministic order for repeated periodic images.
        // Compensate each site separately when many voxels contribute to one mass.
        std::fill_n(out, sites, 0.);
        std::vector<double> correction(sites, 0.);
        for (Index i = 0; i < rows; ++i) {
            if (!std::isfinite(dv[i]) || dv[i] <= 0.)
                throw py::value_error("Voxel volumes must be finite and positive.");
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
    return output;
}

}  // namespace

void register_interpolation(py::module_& m) {
    m.def("viz_sample_weights", &sample, "Apply a checked sparse interpolation stencil.",
          py::arg("offsets").noconvert(), py::arg("ids").noconvert(),
          py::arg("weights").noconvert(), py::arg("values").noconvert());
    m.def("viz_weight_support", &support, "Accumulate per-site support volumes over a batch.",
          py::arg("offsets").noconvert(), py::arg("ids").noconvert(),
          py::arg("weights").noconvert(), py::arg("voxel_volumes").noconvert(),
          py::arg("n_sites").noconvert());
}

}  // namespace measurements
