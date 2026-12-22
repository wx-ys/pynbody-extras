// Generate a bounded batch of world-space rays on an equirectangular or equisolid detector.
#include "measurements/column.hpp"
#include "measurements/kernels.hpp"

#include <algorithm>
#include <cmath>
#include <limits>

namespace py = pybind11;

namespace measurements {
namespace {

using Index = py::ssize_t;
constexpr double disk_limit = 1 - 8 * std::numeric_limits<double>::epsilon();

double nearest(double lo, double hi) {
    return std::clamp(0.0, lo, hi);
}

py::array_t<double> wide_directions(const py::array& x, const py::array& y, const py::array& basis,
                                    Index first, Index stop, double sine) {
    const Index nx = x.size() - 1, ny = y.size() - 1;
    if (nx < 1 || ny < 1 || nx > std::numeric_limits<Index>::max() / ny ||
        first < 0 || stop < first || stop > nx * ny ||
        !(sine >= 0 && sine <= 1) || basis.ndim() != 2 || basis.shape(1) != 3)
        throw py::value_error("Invalid wide-camera geometry or pixel range.");
    const Column a(x, nx + 1, true), b(y, ny + 1, true), matrix(basis, 3, false);
    const double pi = std::acos(-1.0);
    const double xmax = sine > 0 ? 1.0 : (a.single ? static_cast<float>(pi) : pi);
    const double ymax = sine > 0 ? 1.0 : (b.single ? static_cast<float>(pi / 2) : pi / 2);
    const double tolerance = matrix.single ? 1e-6 : 1e-12;
    double axes[3][3];
    for (Index k = 0; k < 3; ++k) {
        for (Index d = 0; d < 3; ++d) axes[k][d] = matrix(k, d);
        for (Index j = 0; j <= k; ++j) {
            double dot = 0;
            for (Index d = 0; d < 3; ++d) dot += axes[k][d] * axes[j][d];
            if (!(std::abs(dot - (j == k ? 1.0 : 0.0)) <= tolerance))
                throw py::value_error("Expected an orthonormal camera basis.");
        }
    }
    const Index count = stop - first;
    py::array_t<double> result({count, Index(3)});
    auto out = result.mutable_unchecked<2>();
    int invalid = 0;
    {
        py::gil_scoped_release release;
        #pragma omp parallel for if(count >= 32768) schedule(static) reduction(|:invalid)
        for (Index row = 0; row < count; ++row) {
            const Index i = (first + row) / ny, j = (first + row) % ny;
            const double x0 = a(i), x1 = a(i + 1), y0 = b(j), y1 = b(j + 1);
            if (!(x0 < x1 && y0 < y1 && x0 >= -xmax && x1 <= xmax && y0 >= -ymax && y1 <= ymax)) {
                invalid = 1;
                continue;
            }
            double u = (x0 + x1) / 2, v = (y0 + y1) / 2;
            double h, t, z;
            if (sine == 0) {
                // Longitude increases toward the horizontal basis vector.
                const double radius = std::cos(v);
                h = radius * std::sin(u);
                t = std::sin(v);
                z = radius * std::cos(u);
            } else {
                const double r2 = u * u + v * v;
                if (r2 >= disk_limit) {
                    // Move the sample inside partially illuminated rim pixels.
                    const double p = nearest(x0, x1), q = nearest(y0, y1);
                    const double closest2 = p * p + q * q;
                    if (closest2 < disk_limit) {
                        const double r = std::sqrt(closest2);
                        const double f = 0.5 * (1 - r) / (std::sqrt(r2) - r);
                        u = p + (u - p) * f;
                        v = q + (v - q) * f;
                    } else {
                        // Empty pixels carry finite placeholder rays and zero area.
                        u = v = 0;
                    }
                }
                const double sin2 = (u * u + v * v) * sine * sine;
                const double radial = 2 * sine * std::sqrt(std::max(0.0, 1 - sin2));
                h = radial * u;
                t = radial * v;
                z = 1 - 2 * sin2;
            }
            for (Index d = 0; d < 3; ++d)
                out(row, d) = h * axes[0][d] + t * axes[1][d] + z * axes[2][d];
        }
    }
    if (invalid) throw py::value_error("Invalid wide camera detector edges.");
    return result;
}

}  // namespace

void register_wide_camera(py::module_& m) {
    m.def("wide_directions", &wide_directions,
          "Transform a range of detector pixels to world-space unit directions.",
          py::arg("x").noconvert(), py::arg("y").noconvert(), py::arg("basis").noconvert(),
          py::arg("first").noconvert(), py::arg("stop").noconvert(), py::arg("sine").noconvert());
}

}  // namespace measurements
