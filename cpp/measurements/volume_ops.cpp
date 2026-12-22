// Cartesian derivatives and separable Gaussian filtering of scalar fields.
#include "measurements/kernels.hpp"

#include <pybind11/numpy.h>
#include <pybind11/stl.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace py = pybind11;

namespace measurements {
namespace {

using Index = py::ssize_t;
using Array = py::array_t<double, 0>;
using Filters = std::array<Array, 3>;
constexpr double missing = std::numeric_limits<double>::quiet_NaN();

bool readable(const py::array& a) {
    return a.attr("flags").attr("aligned").cast<bool>() && a.dtype().attr("isnative").cast<bool>();
}

bool cube(const py::array& a) {
    if (a.ndim() != 3 || !a.shape(0) || !a.shape(1) || !a.shape(2))
        throw py::value_error("Supply a nonempty three-dimensional field.");
    return readable(a) && (Array::check_(a) || py::array_t<float, 0>::check_(a));
}

// Widths are measured between adjacent edges. Differences are taken between
// cell centres, including the two half cells across the periodic seam.
struct Stencil {
    Index left, right;
    double a, b;
};

template<class T>
void differentiate(const py::array& field, Array& result, int axis, const std::vector<Stencil>& stencils) {
    const auto src = field.unchecked<T, 3>();
    auto dst = result.mutable_unchecked<3>();
    const Index rows = field.shape(0) * field.shape(1), ny = field.shape(1), nz = field.shape(2);
    const Index stride = field.strides(axis);
    py::gil_scoped_release release;
    #pragma omp parallel for if(rows * nz >= 32768) schedule(static)
    for (Index row = 0; row < rows; ++row) {
        const Index i = row / ny, j = row % ny;
        for (Index k = 0; k < nz; ++k) {
            const auto& s = stencils[axis == 0 ? i : axis == 1 ? j : k];
            const char* p = reinterpret_cast<const char*>(&src(i, j, k));
            const double l = *reinterpret_cast<const T*>(p + s.left * stride);
            const double r = *reinterpret_cast<const T*>(p + s.right * stride);
            const double v = src(i, j, k);
            dst(i, j, k) = std::isfinite(l) && std::isfinite(v) && std::isfinite(r)
                ? (v - l) * s.a + (r - v) * s.b : missing;
        }
    }
}

py::object gradient(const py::array& field, int axis, const Array& widths, bool periodic) {
    if (!cube(field) || !readable(widths)) return py::none();
    if (axis < 0 || axis >= 3 || widths.ndim() != 1 || widths.shape(0) != field.shape(axis) || widths.size() < 2)
        throw py::value_error("Supply one positive width per cell along the derivative axis.");
    const auto w = widths.unchecked<1>();
    const Index n = widths.size();
    for (Index k = 0; k < n; ++k)
        if (!(w(k) > 0 && std::isfinite(w(k)))) throw py::value_error("Invalid cell width.");
    std::vector<Stencil> stencils(n);
    for (Index k = 0; k < n; ++k) {
        const Index l = k ? k - 1 : periodic ? n - 1 : k;
        const Index r = k + 1 < n ? k + 1 : periodic ? 0 : k;
        const double left = 0.5 * w(k) + 0.5 * w(l), right = 0.5 * w(k) + 0.5 * w(r);
        const double a = k == l ? 0 : k == r ? 1 : 1 / (1 + left / right);
        const double b = k == r ? 0 : k == l ? 1 : 1 / (1 + right / left);
        stencils[k] = {l - k, r - k, a / left, b / right};
    }
    Array result({field.shape(0), field.shape(1), field.shape(2)});
    if (Array::check_(field)) differentiate<double>(field, result, axis, stencils);
    else differentiate<float>(field, result, axis, stencils);
    return result;
}

struct Sample {
    double value, weight;
};

// Reuse the same numerator and support grids for all three passes. Each
// worker owns a complete line while writing its filtered samples back.
void filter_lines(double* data, double* weight, Index size, Index n, Index step,
                  const Array& kernel, bool periodic) {
    const Index radius = kernel.size() / 2;
    if (!radius) return;
    const Index lines = size / n;
    const auto coefficients = kernel.unchecked<1>();
    int threads = 1;
#ifdef _OPENMP
    if (size >= 32768) threads = static_cast<int>(std::min<Index>(lines, omp_get_max_threads()));
#endif
    std::vector<std::vector<Sample>> scratch(threads);
    for (auto& line : scratch) line.resize(n + 2 * radius);
    #pragma omp parallel for if(threads > 1) num_threads(threads) schedule(static)
    for (Index line = 0; line < lines; ++line) {
        int id = 0;
#ifdef _OPENMP
        id = omp_get_thread_num();
#endif
        auto* samples = scratch[id].data();
        const Index start = (line / step) * n * step + line % step;
        for (Index k = 0; k < n; ++k) {
            const Index i = start + k * step;
            samples[k + radius] = {data[i], weight[i]};
        }
        // Outside a finite box the scratch padding stays zero.
        if (periodic) {
            for (Index k = 0; k < radius; ++k) {
                samples[k] = samples[n + k];
                samples[radius + n + k] = samples[radius + k];
            }
        }
        for (Index k = 0; k < n; ++k) {
            double value = 0, total = 0;
            for (Index j = 0; j <= 2 * radius; ++j) {
                value += samples[k + j].value * coefficients(j);
                total += samples[k + j].weight * coefficients(j);
            }
            data[start + k * step] = value;
            weight[start + k * step] = total;
        }
    }
}

template<class T>
void filter(const py::array& field, Array& result, Array& support, const Filters& kernels, bool periodic) {
    const auto src = field.unchecked<T, 3>();
    double* dst = result.mutable_data();
    double* weight = support.mutable_data();
    const Index size = result.size(), ny = field.shape(1), nz = field.shape(2), rows = size / nz;
    py::gil_scoped_release release;
    #pragma omp parallel for if(size >= 32768) schedule(static)
    for (Index row = 0; row < rows; ++row) {
        for (Index k = 0; k < nz; ++k) {
            const double f = src(row / ny, row % ny, k);
            dst[row * nz + k] = std::isfinite(f) ? f : 0;
            weight[row * nz + k] = std::isfinite(f) ? 1 : 0;
        }
    }
    Index step = size;
    for (int axis = 0; axis < 3; ++axis) {
        step /= src.shape(axis);
        filter_lines(dst, weight, size, src.shape(axis), step, kernels[axis], periodic);
    }
    #pragma omp parallel for if(size >= 32768) schedule(static)
    for (Index row = 0; row < rows; ++row) {
        for (Index k = 0; k < nz; ++k) {
            const Index i = row * nz + k;
            dst[i] = weight[i] > 0 && std::isfinite(src(row / ny, row % ny, k)) ? dst[i] / weight[i] : missing;
        }
    }
}

py::object smooth(const py::array& field, const Filters& kernels, bool periodic) {
    if (!cube(field)) return py::none();
    for (int axis = 0; axis < 3; ++axis) {
        const auto& kernel = kernels[axis];
        if (!readable(kernel)) return py::none();
        if (kernel.ndim() != 1 || kernel.size() % 2 != 1 || kernel.size() / 2 >= field.shape(axis))
            throw py::value_error("Supply an odd filter with radius below the axis length.");
        const auto w = kernel.unchecked<1>();
        for (Index i = 0; i < kernel.size(); ++i)
            if (!(std::isfinite(w(i)) && w(i) >= 0)) throw py::value_error("Invalid filter weight.");
        if (w(kernel.size() / 2) <= 0) throw py::value_error("Expected positive centre weight.");
    }
    Array result({field.shape(0), field.shape(1), field.shape(2)}), support(result.size());
    if (Array::check_(field)) filter<double>(field, result, support, kernels, periodic);
    else filter<float>(field, result, support, kernels, periodic);
    return result;
}

}  // namespace

void register_volume_ops(py::module_& m) {
    m.def("volume_smooth", &smooth, "Filter finite cells and preserve the original missing samples.",
          py::arg("field").noconvert(), py::arg("kernels").noconvert(), py::arg("periodic"));
    m.def("volume_gradient", &gradient, "Differentiate a scalar grid at physical cell centres.",
          py::arg("field").noconvert(), py::arg("axis"), py::arg("widths").noconvert(), py::arg("periodic"));
}

}  // namespace measurements
