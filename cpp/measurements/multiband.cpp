// Combine linear image planes in one pass without allocating a channel stack.
#include "measurements/column.hpp"
#include "measurements/kernels.hpp"

#include <pybind11/stl.h>

#include <algorithm>
#include <cmath>
#include <limits>
#include <optional>

namespace py = pybind11;

namespace measurements {
namespace {

using Array = py::array_t<double, 0>;

std::optional<Column> plane(const py::array& input, const py::array& reference) {
    if (input.ndim() != 2 || input.shape(0) != reference.shape(0) || input.shape(1) != reference.shape(1))
        throw py::value_error("Expected matching two-dimensional image planes.");
    // Column checks alignment, byte order and both supported floating types.
    try {
        return Column(input, input.shape(0), false, true);
    } catch (const py::value_error&) {
        return std::nullopt;
    }
}

double display_value(double value) {
    return std::isfinite(value) && value > 0 ? value : 0;
}

double stretch(double value, double softening) {
    const double scaled = value / softening;
    return std::isfinite(scaled) ? std::asinh(scaled) : std::log(value) - std::log(softening) + std::log(2.);
}

std::optional<Array> multiband_rgb(const py::array& red, const py::array& green, const py::array& blue,
                                   double white, std::optional<double> softening) {
    if (!(white > 0 && std::isfinite(white)) ||
        (softening && !(*softening > 0 && std::isfinite(*softening))))
        throw py::value_error("Expected finite positive white and softening.");
    const auto r = plane(red, red), g = plane(green, red), b = plane(blue, red);
    if (!r || !g || !b) return std::nullopt;
    const auto rows = red.shape(0), cols = red.shape(1), size = red.size();
    const double normalization = softening ? stretch(white, *softening) : 0;
    // A very faint white point can make the peak gain overflow before
    // clipping. Replay in log space for this exceptional scale.
    if (softening && normalization < 2048 / std::numeric_limits<double>::max())
        return std::nullopt;
    Array rgb({rows, cols, py::ssize_t{3}});
    auto out = rgb.mutable_unchecked<3>();
    {
        py::gil_scoped_release release;
        #pragma omp parallel for if(size >= 65536 && rows >= 32) schedule(static)
        for (py::ssize_t i = 0; i < rows; ++i) {
            for (py::ssize_t j = 0; j < cols; ++j) {
                const double x = display_value((*r)(i, j)), y = display_value((*g)(i, j)),
                             z = display_value((*b)(i, j));
                const double peak = std::max({x, y, z});
                double divisor = white, tone = 1;
                if (softening && peak > 0) {
                    divisor = peak;
                    tone = stretch(peak, *softening) / normalization;
                }
                out(i, j, 0) = std::min(x / divisor * tone, 1.);
                out(i, j, 1) = std::min(y / divisor * tone, 1.);
                out(i, j, 2) = std::min(z / divisor * tone, 1.);
            }
        }
    }
    return rgb;
}

double scaled_ratio(double x, double y, double scale) {
    const double ratio = x / y;
    if (scale == 1 || x == 0 || std::isnormal(ratio)) return ratio * scale;
    // A unit conversion can restore an otherwise unrepresentable quotient.
    int ex, ey, es;
    const double mx = std::frexp(x, &ex), my = std::frexp(y, &ey), ms = std::frexp(scale, &es);
    return std::ldexp(mx / my * ms, ex - ey + es);
}

std::optional<Array> multiband_compare(const py::array& first, const py::array& second, double scale,
                                       bool color) {
    if (!(scale > 0 && std::isfinite(scale)))
        throw py::value_error("Expected a finite positive unit conversion.");
    const auto a = plane(first, first), b = plane(second, first);
    if (!a || !b) return std::nullopt;
    const auto rows = first.shape(0), cols = first.shape(1), size = first.size();
    const double log_scale = std::log10(scale);
    const double missing = std::numeric_limits<double>::quiet_NaN();
    Array result({rows, cols});
    auto out = result.mutable_unchecked<2>();
    {
        py::gil_scoped_release release;
        #pragma omp parallel for if(size >= 65536 && rows >= 32) schedule(static)
        for (py::ssize_t i = 0; i < rows; ++i) {
            for (py::ssize_t j = 0; j < cols; ++j) {
                const double x = (*a)(i, j), y = (*b)(i, j);
                double value = missing;
                if (std::isfinite(x) && std::isfinite(y) && y != 0) {
                    if (!color) {
                        value = scaled_ratio(x, y, scale);
                    } else if (x > 0 && y > 0) {
                        // The flux ratio itself can underflow or overflow.
                        value = -2.5 * (std::log10(x) - std::log10(y) + log_scale);
                    }
                }
                out(i, j) = std::isfinite(value) ? value : missing;
            }
        }
    }
    return result;
}

}  // namespace

void register_multiband(py::module_& m) {
    m.def("multiband_rgb", &multiband_rgb,
          "Interleave linear channels with an optional peak asinh stretch and display clipping.",
          py::arg("red").noconvert(), py::arg("green").noconvert(), py::arg("blue").noconvert(),
          py::arg("white"), py::arg("softening"));
    m.def("multiband_compare", &multiband_compare,
          "Compute a scaled ratio or magnitude difference between two image planes.",
          py::arg("first").noconvert(), py::arg("second").noconvert(), py::arg("scale"), py::arg("color"));
}

}  // namespace measurements
