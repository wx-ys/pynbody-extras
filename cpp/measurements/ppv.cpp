#include "measurements/column.hpp"
#include "measurements/kernels.hpp"

#include <pybind11/numpy.h>

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <vector>

namespace py = pybind11;

namespace measurements {
namespace {

using Index = py::ssize_t;
using Vector = py::array_t<double, 0>;
using Pixels = py::array_t<Index, 0>;

void check_vector(const py::array& array) {
    if (array.ndim() != 1 || !array.attr("flags").attr("aligned").cast<bool>() ||
        !array.dtype().attr("isnative").cast<bool>())
        throw py::value_error("Expected an aligned, native-endian vector");
}

struct Line {
    Index pixel;
    Index first_positive;
    double weight;
};

py::array_t<double> ppv_broaden_columns(const Vector& edges, const py::array& velocity, const Vector& sigma,
                                        const py::array& weights, const Pixels& pixels, Index size,
                                        const py::function& ndtr) {
    check_vector(edges);
    check_vector(sigma);
    check_vector(pixels);
    const Index n = velocity.size(), ne = edges.size(), channels = ne - 1;
    if (sigma.size() != n || weights.size() != n || pixels.size() != n)
        throw py::value_error("Expected one velocity, width, weight and pixel per particle");
    constexpr Index max_elements = std::numeric_limits<Index>::max() / sizeof(double);
    if (ne < 2 || ne >= max_elements || size < 0 || size > max_elements / channels)
        throw py::value_error("Invalid PPV cube dimensions");

    const auto edge = edges.unchecked<1>();
    const Column v(velocity, n, true);
    const auto s = sigma.unchecked<1>();
    const Column w(weights, n, true);
    const auto p = pixels.unchecked<1>();
    for (Index j = 0; j < ne; ++j) {
        if (!std::isfinite(edge(j)) || (j && edge(j) <= edge(j - 1)))
            throw py::value_error("Velocity edges must be finite and strictly increasing");
    }

    py::array_t<double> result({size, channels});
    double* out = result.mutable_data();
    Index broad = 0;
    {
        py::gil_scoped_release release;
        std::fill_n(out, size * channels, 0.0);
        // The Python reference deposits *all* sharp lines before any broad ones.
        for (Index i = 0; i < n; ++i) {
            const Index pixel = p(i);
            if (pixel == -1) continue;
            if (pixel < 0 || pixel >= size)
                throw std::invalid_argument("Pixel index outside the PPV grid");
            if (!(s(i) >= 0.0) || !std::isfinite(s(i)))
                throw std::invalid_argument("Expected finite nonnegative line widths");
            if (s(i) > 0.0) {
                ++broad;
                continue;
            }
            const double x = v(i);
            if (!(x >= edge(0) && x <= edge(channels))) continue;
            // BinAxis.assign on contiguous bins, including the last right edge.
            Index lo = 0, hi = channels;
            while (hi - lo > 1) {
                const Index mid = lo + (hi - lo) / 2;
                if (x >= edge(mid)) lo = mid;
                else hi = mid;
            }
            out[pixel * channels + lo] += w(i);
        }
    }

    if (broad) {
        // One reusable in-place CDF buffer, at most 2 MiB or one line.
        const Index stride = ne + 1;
        const Index capacity = std::min(broad, std::max<Index>(1, 262144 / stride));
        py::array_t<double> cdf(capacity * stride);
        std::vector<Line> lines;
        lines.reserve(capacity);
        Index i = 0;
        while (i < n) {
            lines.clear();
            {
                double* offsets = cdf.mutable_data();
                py::gil_scoped_release release;
                while (i < n && static_cast<Index>(lines.size()) < capacity) {
                    const Index k = i++;
                    const Index pixel = p(k);
                    if (pixel == -1 || s(k) == 0.0) continue;
                    if (pixel < 0 || pixel >= size)
                        throw std::invalid_argument("Pixel index outside the PPV grid");
                    double* row = offsets + lines.size() * stride;
                    const double center = v(k), width = s(k);
                    Index first = ne;
                    row[ne] = 0.0;
                    for (Index j = 0; j < ne; ++j) {
                        const double x = (edge(j) - center) / width;
                        row[j] = -std::abs(x);
                        // The crossing channel needs +x while its right neighbour
                        // needs -x. 1 - ndtr(-x) would round differently near 0.
                        if (x > 0.0 && first == ne) {
                            first = j;
                            row[ne] = x;
                        }
                    }
                    lines.push_back({pixel, first, w(k)});
                }
            }
            if (lines.empty()) break;
            // Reuse the very same SciPy ufunc, including its extreme-tail behaviour.
            const Index filled = static_cast<Index>(lines.size()) * stride;
            py::object block = cdf[py::slice(0, filled, 1)];
            ndtr(block, block);
            {
                const double* row = cdf.data();
                py::gil_scoped_release release;
                for (const auto& line : lines) {
                    double* spectrum = out + line.pixel * channels;
                    for (Index j = 0; j < channels; ++j) {
                        const double upper = j + 1 == line.first_positive ? row[ne] : row[j + 1];
                        const double fraction = j < line.first_positive ? upper - row[j] : row[j] - upper;
                        // NumPy rounds the product before np.add.at, even on FMA targets.
                        const volatile double flux = line.weight * fraction;
                        spectrum[j] += flux;
                    }
                    row += stride;
                }
            }
        }
    }
    {
        py::gil_scoped_release release;
        for (Index j = 0; j < size * channels; ++j)
            if (!std::isfinite(out[j]))
                throw std::invalid_argument("Channel sums must be finite.");
    }
    return result;
}

}  // namespace

void register_ppv(py::module_& m) {
    // Keep the original strict double-only entry point for older callers.
    m.def("ppv_broaden", [](const Vector& edges, const Vector& velocity, const Vector& sigma,
                           const Vector& weights, const Pixels& pixels, Index size, const py::function& ndtr) {
              return ppv_broaden_columns(edges, velocity, sigma, weights, pixels, size, ndtr);
          },
          "Deposit sharp and broadened lines in input order within each group. Pixel -1 lies outside.",
          py::arg("edges").noconvert(), py::arg("velocity").noconvert(), py::arg("sigma").noconvert(),
          py::arg("weights").noconvert(), py::arg("pixels").noconvert(), py::arg("size"), py::arg("ndtr"));
    m.def("ppv_broaden_columns", &ppv_broaden_columns,
          "Borrow float32 or float64 velocities and weights, integrating each channel in double precision.",
          py::arg("edges").noconvert(), py::arg("velocity").noconvert(), py::arg("sigma").noconvert(),
          py::arg("weights").noconvert(), py::arg("pixels").noconvert(), py::arg("size"), py::arg("ndtr"));
}

}  // namespace measurements
