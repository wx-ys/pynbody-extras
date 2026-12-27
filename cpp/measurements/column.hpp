#pragma once

#include <pybind11/numpy.h>

namespace measurements {

// Match a separate binary64 multiply and sum, even with FMA contraction.
inline double rounded_product(double a, double b) {
    const volatile double result = a * b;
    return result;
}

inline bool readable(const pybind11::array& a) {
    return a.attr("flags").attr("aligned").cast<bool>() && a.dtype().attr("isnative").cast<bool>();
}

inline void check_vector(const pybind11::array& a, const char* message = "Expected an aligned, native-endian vector") {
    if (a.ndim() != 1 || !readable(a)) throw pybind11::value_error(message);
}

// Keep the Python owners alive for the duration of the call. Both component
// views and scalar columns may be reversed, broadcast or non-contiguous.
struct Column {
    using Index = pybind11::ssize_t;
    const char* data;
    Index row_stride, col_stride, width;
    bool single;

    Column(const pybind11::array& a, Index rows, bool scalar, bool allow_empty = false)
        : data(static_cast<const char*>(a.data())), row_stride(0), col_stride(0),
          width(1), single(pybind11::array_t<float, 0>::check_(a)) {
        if ((a.ndim() != 1 && (scalar || a.ndim() != 2)) || a.shape(0) != rows ||
            !readable(a) ||
            !(single || pybind11::array_t<double, 0>::check_(a)))
            throw pybind11::value_error("Expected aligned real columns with matching row counts");
        row_stride = a.strides(0);
        if (a.ndim() == 2) {
            width = a.shape(1);
            col_stride = a.strides(1);
            if (!allow_empty && width < 1) throw pybind11::value_error("Empty field component axis");
        }
    }

    double operator()(Index row, Index col = 0) const {
        const char* p = data + row * row_stride + col * col_stride;
        return single ? static_cast<double>(*reinterpret_cast<const float*>(p))
                      : *reinterpret_cast<const double*>(p);
    }
};

// Dispatch once before a vector reduction. Inputs are validated while the GIL
// is held. Every value is promoted to double before arithmetic.
template<class F>
auto with_vector(const pybind11::array& a, F consume) {
    if (pybind11::array_t<float, 0>::check_(a)) return consume(a.unchecked<float, 1>());
    if (pybind11::array_t<double, 0>::check_(a)) return consume(a.unchecked<double, 1>());
    throw pybind11::type_error("Expected a float32 or float64 vector");
}

}  // namespace measurements
