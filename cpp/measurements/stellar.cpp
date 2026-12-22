// Attenuate unresolved stellar sources by grey or RGB extinction up to each source.
#include "measurements/kernels.hpp"

#include <pybind11/numpy.h>
#include <pybind11/stl.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <optional>
#include <stdexcept>
#include <vector>

namespace py = pybind11;

namespace measurements {
namespace {

using Index = py::ssize_t;
using Indices = py::array_t<Index, 0>;
using Array = py::array_t<double, 0>;
using RGB = std::array<double, 3>;

bool readable(const py::array& input) {
    return input.attr("flags").attr("aligned").cast<bool>() && input.dtype().attr("isnative").cast<bool>();
}

struct Edge {
    double distance;
    RGB tau;
};

// Source order is stable within a pixel, but depths can arrive in any order.
// Interpolate the local optical-depth prefix as in NumPy, clamping both ends.
RGB transmission(const std::vector<Edge>& edges, double depth, int bands) {
    if (depth <= 0 || edges.size() == 1) return {1, 1, 1};
    const auto hi = std::upper_bound(edges.begin(), edges.end(), depth,
                                     [](double x, const Edge& edge) { return x < edge.distance; });
    const Edge& lo = hi[-1];
    RGB result = lo.tau;
    if (hi != edges.end() && depth > lo.distance) {
        for (int k = 0; k < bands; ++k) {
            const double slope = (hi->tau[k] - lo.tau[k]) / (hi->distance - lo.distance);
            result[k] += slope * (depth - lo.distance);
        }
    }
    for (int k = 0; k < bands; ++k) result[k] = std::exp(-result[k]);
    if (bands == 1) result.fill(result[0]);
    return result;
}

std::optional<Array> stellar_light(Index first, const Indices& pixel, const Array& depth, const Array& rgb,
                                   const Array& lengths, const Indices& offsets, const Array& opacity,
                                   const std::optional<Array>& entry) {
    const Index sources = pixel.size(), segments = lengths.size();
    if (first < 0 || pixel.ndim() != 1 || depth.ndim() != 1 || depth.size() != sources ||
        rgb.ndim() != 2 || rgb.shape(0) != sources || rgb.shape(1) != 3)
        throw py::value_error("Expected a nonnegative batch start and matching pixel, depth and RGB sources.");
    if (offsets.ndim() != 1 || !offsets.size() || lengths.ndim() != 1 ||
        !(opacity.ndim() == 1 || (opacity.ndim() == 2 && opacity.shape(1) == 3)) ||
        opacity.shape(0) != segments)
        throw py::value_error("Expected offsets and matching segment lengths and grey or RGB opacities.");
    const Index rays = offsets.size() - 1;
    if (entry && (entry->ndim() != 1 || entry->size() != rays))
        throw py::value_error("Expected one entry depth per ray.");
    if (!readable(pixel) || !readable(depth) || !readable(rgb) || !readable(lengths) ||
        !readable(offsets) || !readable(opacity) || (entry && !readable(*entry)))
        return std::nullopt;

    const auto pixels = pixel.unchecked<1>(), rows = offsets.unchecked<1>();
    const auto z = depth.unchecked<1>(), dl = lengths.unchecked<1>();
    const auto origins = entry ? entry->unchecked<1>() : z;
    const auto light = rgb.unchecked<2>();
    const auto alpha = opacity.unchecked();
    const int bands = opacity.ndim() == 1 ? 1 : 3;
    if (rows(0) != 0 || rows(rays) != segments)
        throw py::value_error("Expected offsets from zero through the segment count.");
    Array image({rays, Index{3}});
    auto out = image.mutable_unchecked<2>();
    {
        py::gil_scoped_release release;
        std::vector<Edge> edges;
        Index star = 0;
        for (Index row = 0; row < rays; ++row) {
            const Index start = rows(row), stop = rows(row + 1);
            if (stop < start || stop > segments)
                throw std::invalid_argument("Expected nondecreasing offsets inside the segment buffer.");
            for (int k = 0; k < 3; ++k) out(row, k) = 0;
            if (star == sources || pixels(star) < first || pixels(star) - first != row) continue;

            // Only build prefixes on occupied rays. Independent sums avoid losing
            // weak absorption after an opaque ray. A missed ray has no entry.
            const double origin = entry && start < stop ? origins(row) : 0;
            if (!(origin >= 0 && std::isfinite(origin)))
                throw std::invalid_argument("Expected finite nonnegative ray entry depths.");
            edges.clear();
            Edge edge{};
            edges.push_back(edge);
            for (Index i = start; i < stop; ++i) {
                const double length = dl(i);
                edge.distance += length;
                if (!(length > 0 && std::isfinite(edge.distance)))
                    throw std::invalid_argument("Expected positive lengths and finite path distances.");
                for (int k = 0; k < bands; ++k) {
                    const double coefficient = bands == 1 ? alpha(i) : alpha(i, k);
                    edge.tau[k] += length * coefficient;
                    if (!(coefficient >= 0 && std::isfinite(edge.tau[k])))
                        throw std::invalid_argument("Stellar optical depths must remain finite and nonnegative.");
                }
                edges.push_back(edge);
            }
            const Index id = pixels(star);
            do {
                if (!(z(star) >= 0 && std::isfinite(z(star))))
                    throw std::invalid_argument("Expected finite nonnegative stellar depths.");
                const RGB weight = transmission(edges, z(star) - origin, bands);
                for (int k = 0; k < 3; ++k) {
                    out(row, k) += light(star, k) * weight[k];
                    if (!(light(star, k) >= 0 && std::isfinite(out(row, k))))
                        throw std::invalid_argument("Stellar intensities must remain finite and nonnegative.");
                }
            } while (++star < sources && pixels(star) == id);
        }
        if (star != sources)
            throw std::invalid_argument("Expected sorted pixel indices within this batch.");
    }
    return image;
}

}  // namespace

void register_stellar(py::module_& m) {
    m.def("stellar_light", &stellar_light,
          "Return attenuated stellar RGB per ray, or None for NumPy replay.",
          py::arg("first"), py::arg("pixel").noconvert(), py::arg("depth").noconvert(),
          py::arg("rgb").noconvert(), py::arg("lengths").noconvert(), py::arg("offsets").noconvert(),
          py::arg("opacity").noconvert(), py::arg("entry").noconvert());
}

}  // namespace measurements
