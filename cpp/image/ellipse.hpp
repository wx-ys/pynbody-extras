// Detector geometry, bilinear sampling and small harmonic least-squares systems.
#pragma once

#include <pybind11/numpy.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <initializer_list>
#include <limits>

namespace image::ellipse {
namespace py = pybind11;
constexpr double pi = 3.14159265358979323846;
constexpr double missing = std::numeric_limits<double>::quiet_NaN();
using Array = py::array_t<double, py::array::c_style | py::array::forcecast>;

struct Axis {
    const double* coord;
    py::ssize_t n;
    double inverse = 0;

    explicit Axis(const Array& values) : coord(values.data()), n(values.size()) {
        if (values.ndim() != 1 || n < 2 || !std::isfinite(coord[0]))
            throw py::value_error("Expected at least two finite pixel centres per axis");
        const double spacing = (coord[n - 1] - coord[0]) / (n - 1);
        bool regular = std::isfinite(spacing);
        for (py::ssize_t i = 1; i < n; ++i) {
            const double delta = coord[i] - coord[i - 1];
            if (!(delta > 0 && std::isfinite(delta)))
                throw py::value_error("Pixel centres must increase strictly");
            if (std::abs(delta - spacing) > 1.e-10 * spacing) regular = false;
        }
        if (regular && std::isfinite(1 / spacing)) inverse = 1 / spacing;
    }

    bool contains(double p) const { return p >= coord[0] && p <= coord[n - 1]; }

    py::ssize_t index(double p, double& fraction) const {
        // p is in bounds. Check the bracket even for nominally uniform axes.
        py::ssize_t i = inverse ? std::min(n - 2, static_cast<py::ssize_t>((p - coord[0]) * inverse)) : 0;
        if (!inverse || p < coord[i] || p > coord[i + 1])
            i = std::upper_bound(coord, coord + n - 1, p) - coord - 1;
        fraction = (p - coord[i]) / (coord[i + 1] - coord[i]);
        return i;
    }
};

struct Detector {
    const double* data;
    Axis x, y;
    double pixel;

    // Also retain the detector weights when projecting measurement errors.
    struct Stencil {
        py::ssize_t base;
        std::array<double, 4> weight;
    };

    Stencil stencil(py::ssize_t i, py::ssize_t j, double dx, double dy) const {
        return {j * x.n + i, {(1 - dx) * (1 - dy), dx * (1 - dy), (1 - dx) * dy, dx * dy}};
    }

    double interpolate(double u, double v, Stencil* out = nullptr) const {
        if (!x.contains(u) || !y.contains(v)) return missing;
        double dx, dy;
        const auto i = x.index(u, dx), j = y.index(v, dy);
        if (out) *out = stencil(i, j, dx, dy);
        const double* p = data + j * x.n + i;
        const double* q = p + x.n;
        // All four neighbours must be usable. Differencing preserves a constant sky.
        const double bottom = p[0] + dx * (p[1] - p[0]);
        const double top = q[0] + dx * (q[1] - q[0]);
        return bottom + dy * (top - bottom);
    }
};

// The angular law belongs to each solver. Both project a point in the
// ellipse frame to the same detector and require four usable neighbours.
struct EllipseFrame {
    double x, y, c, s;
    EllipseFrame(double x0, double y0, double pa) : x(x0), y(y0), c(std::cos(pa)), s(std::sin(pa)) {}

    std::array<double, 2> coordinates(double r, double u, double v) const {
        return {x + r * (c * u - s * v), y + r * (s * u + c * v)};
    }

    double sample(const Detector& image, double r, double u, double v, Detector::Stencil* out = nullptr) const {
        const auto p = coordinates(r, u, v);
        return image.interpolate(p[0], p[1], out);
    }
};

inline void align_arrays(std::initializer_list<Array*> arrays) {
    for (auto* array : arrays)
        if (reinterpret_cast<std::uintptr_t>(array->data()) % alignof(double))
            *array = array->attr("copy")().cast<Array>();
}

inline Detector detector(const Array& pixels, const Array& x, const Array& y, double pixel) {
    const Detector image{pixels.data(), Axis(x), Axis(y), pixel};
    if (pixels.ndim() != 2 || pixels.shape(0) != image.y.n || pixels.shape(1) != image.x.n)
        throw py::value_error("Image shape must match (y, x) centres");
    return image;
}

// Reuse the triangular factor of X^T X for the fitted coefficient weights.
template<std::size_t N>
struct NormalSystem {
    double matrix[N][N + 1]{};

    void add(const std::array<double, N>& basis, double value, double weight = 1.) {
        for (std::size_t i = 0; i < N; ++i) {
            const double row = weight * basis[i];
            for (std::size_t j = i; j < N; ++j) matrix[i][j] += row * basis[j];
            matrix[i][N] += row * value;
        }
    }

    // With an unchanged design and weights, eliminate only the new right hand side.
    bool solve(std::array<double, N>& coeff, double weight, bool reuse = false) {
        // Symmetric elimination. Reject singular or poorly constrained arcs.
        for (std::size_t i = 0; i < N; ++i) {
            if (matrix[i][i] < 1.e-10 * weight) return false;
            for (std::size_t j = i + 1; j < N; ++j) {
                const double ratio = matrix[i][j] / matrix[i][i];
                for (std::size_t k = reuse ? N : j; k <= N; ++k) matrix[j][k] -= ratio * matrix[i][k];
            }
        }
        for (std::size_t i = N; i-- > 0;) {
            double rhs = matrix[i][N];
            for (std::size_t j = i + 1; j < N; ++j) rhs -= matrix[i][j] * coeff[j];
            coeff[i] = rhs / matrix[i][i];
            if (!std::isfinite(coeff[i])) return false;
        }
        return true;
    }

    std::array<double, N> inverse_column(std::size_t i) const {
        // The upper triangle holds D U, where X^T X = U^T D U.
        std::array<double, N> z{};
        z[i] = 1;
        for (std::size_t j = i; j < N; ++j) {
            const double scaled = z[j] / matrix[j][j];
            for (std::size_t k = j + 1; k < N; ++k) z[k] -= scaled * matrix[j][k];
        }
        for (std::size_t j = N; j-- > 0;) {
            for (std::size_t k = j + 1; k < N; ++k) z[j] -= z[k] * matrix[j][k];
            z[j] /= matrix[j][j];
        }
        return z;
    }
};

}  // namespace image::ellipse
