#include "measurements/kernels.hpp"

#include <pybind11/numpy.h>

#include <algorithm>
#include <cmath>
#include <limits>

namespace py = pybind11;

namespace measurements {
namespace {

using Array = py::array_t<double, 0>;

// Return ascending row indices. None requests a replay of the entire iteration
// with NumPy, including its exact BLAS and hypot rounding at either boundary.
py::object ellipsoid_indices(const Array& xyz, const Array& frame, const Array& ratios,
                             double low, double high, double factor) {
    if (xyz.ndim() != 2 || xyz.shape(1) != 3 || frame.ndim() != 2 ||
        frame.shape(0) != 3 || frame.shape(1) != 3 ||
        ratios.ndim() != 1 || ratios.shape(0) != 3)
        throw py::value_error("Expected positions (N,3), axes (3,3) and ratios (3,)");
    for (const auto* input : {&xyz, &frame, &ratios}) {
        if (!input->attr("flags").attr("aligned").cast<bool>())
            return py::none();
    }
    const auto pos = xyz.unchecked<2>();
    const auto basis = frame.unchecked<2>();
    const auto axis = ratios.unchecked<1>();
    const double q = std::min({axis(0), axis(1), axis(2)});
    const double low2 = low * low, high2 = high * high;
    if (!(q > 0 && factor > 0 && low >= 0 && low < high) ||
        !std::isnormal(high2) || (low > 0 && !std::isnormal(low2)))
        return py::none();

    // The basis is orthonormal and the largest axis ratio is 1. The dot
    // products have O(eps * |x|) absolute error, amplified by at most 1/q
    // after dividing by the axis ratios. Allow ample margin for both paths'
    // rotations, scaling, norm and squared comparisons. Defer very thin fits.
    const double guard = 128 * std::numeric_limits<double>::epsilon() / q;
    if (guard > 0.01)
        return py::none();
    const double lower_margin = guard * low2, upper_margin = guard * high2;
    double transform[3][3];
    for (int j = 0; j < 3; ++j)
        for (int i = 0; i < 3; ++i)
            transform[j][i] = basis(i, j) * (factor / axis(j));

    const auto n = pos.shape(0);
    py::array_t<py::ssize_t> rows(n);
    auto* out = rows.mutable_data();
    py::ssize_t count = 0;
    bool uncertain = false;
    {
        py::gil_scoped_release release;
        for (py::ssize_t i = 0; i < n; ++i) {
            const double x = pos(i, 0), y = pos(i, 1), z = pos(i, 2);
            double r2 = 0;
            for (const auto& e : transform) {
                const double a = x * e[0] + y * e[1] + z * e[2];
                r2 += a * a;
            }
            if (!std::isfinite(r2) || std::abs(r2 - high2) <= upper_margin ||
                (low > 0 && std::abs(r2 - low2) <= lower_margin)) {
                uncertain = true;
                break;
            }
            if (r2 >= low2 && r2 < high2)
                out[count++] = i;
        }
    }
    if (uncertain)
        return py::none();
    return rows[py::slice(0, count, 1)];
}

}  // namespace

void register_ellipsoid(py::module_& m) {
    m.def("ellipsoid_indices", &ellipsoid_indices,
          py::arg("xyz").noconvert(), py::arg("frame").noconvert(),
          py::arg("ratios").noconvert(), py::arg("low"), py::arg("high"), py::arg("factor"));
}

}  // namespace measurements
