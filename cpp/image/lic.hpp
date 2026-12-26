// Shared sampling on a uniform detector. Inputs are borrowed for one call.
#pragma once

#include <pybind11/complex.h>
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>

#include <cmath>
#include <complex>
#include <cstdint>
#include <limits>
#include <stdexcept>

namespace lic {
namespace py = pybind11;

using Point = std::complex<double>;
template<class T> using Array = py::array_t<T, py::array::c_style | py::array::forcecast>;

template<class T>
void align_input(Array<T>& a) {
    if (reinterpret_cast<std::uintptr_t>(a.data()) % alignof(T) != 0)
        a = a.attr("copy")().template cast<Array<T>>();
}

inline bool valid(Point p) {
    return std::isfinite(p.real()) && std::isfinite(p.imag());
}

// Scale by the larger component to avoid overflow. A single rounding of
// 1 + q*q matches the vectorized complex magnitude on FMA-enabled NumPy.
inline double magnitude(Point v) {
    if (!valid(v)) return NAN;
    const double a = std::abs(v.real()), b = std::abs(v.imag());
    const double hi = a > b ? a : b, lo = a > b ? b : a;
    if (!hi) return 0;
    const double q = lo / hi;
    return hi * std::sqrt(std::fma(q, q, 1.0));
}

inline Point direction(Point v) {
    double length = magnitude(v);
    if (!(length > 0)) return {NAN, 0};
    // A finite vector may have an overflowing norm or reciprocal. Scale
    // its components separately before normalizing in these rare cases.
    if (!std::isfinite(length) || length < std::numeric_limits<double>::min()) {
        const double scale = std::fmax(std::abs(v.real()), std::abs(v.imag()));
        v = Point(v.real() / scale, v.imag() / scale);
        length = magnitude(v);
    }
    return v * (1.0 / length);
}

struct Grid {
    py::ssize_t ny, nx;

    template<class F>
    auto interpolate(Point p, F get) const -> decltype(get(py::ssize_t{})) {
        using T = decltype(get(py::ssize_t{}));
        const double x = p.real(), y = p.imag();
        if (!(x >= 0 && x <= nx - 1 && y >= 0 && y <= ny - 1))
            return T(std::numeric_limits<double>::quiet_NaN());
        const auto i = static_cast<py::ssize_t>(x);
        const auto j = static_cast<py::ssize_t>(y);
        const double fx = x - i, fy = y - j;
        const auto lo = j * nx + i;
        // Never read a zero-weight neighbour beyond a boundary or inside a hole.
        const auto hi = fy == 0 ? lo : lo + nx;
        const int right = fx != 0;
        const auto a = get(lo) * (1 - fx) + get(lo + right) * fx;
        const auto b = get(hi) * (1 - fx) + get(hi + right) * fx;
        return a * (1 - fy) + b * fy;
    }

    template<class T>
    T sample(const T* data, Point p) const {
        return interpolate(p, [data](py::ssize_t i) { return data[i]; });
    }

    Point advance(const Point* field, Point p, Point& tangent, double signed_step) const {
        const Point mid = p + (0.5 * signed_step) * tangent;
        p += signed_step * direction(sample(field, mid));
        tangent = direction(sample(field, p));
        return valid(tangent) ? p : Point(NAN, 0);
    }
};

inline Grid grid(const Array<Point>& field) {
    if (field.ndim() != 2 || field.size() == 0)
        throw std::invalid_argument("Expected a nonempty 2-D vector field.");
    return {field.shape(0), field.shape(1)};
}

void bind_steady(py::module_& m);
void bind_fast(py::module_& m);
void bind_unsteady(py::module_& m);
}  // namespace lic
