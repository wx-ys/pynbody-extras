// Evaluate visual emission and grey absorption on already selected ray samples.
#include "measurements/column.hpp"
#include "measurements/kernels.hpp"

#include <pybind11/stl.h>

#include <array>
#include <cmath>
#include <optional>
#include <tuple>
#include <vector>

namespace py = pybind11;

namespace measurements {
namespace {

using Index = py::ssize_t;
using Array = py::array_t<double, 0>;
using RGB = std::array<double, 3>;
using Bounds = std::array<double, 2>;
using Input = std::optional<py::array>;
// Python resolves units first. The descriptors retain the NumPy owners for
// the duration of the call, including negative and broadcast strides.
using Response = std::tuple<std::optional<RGB>, double, Input, double, Input,
                            double, double, std::optional<Bounds>, bool>;

bool supported(const py::array& a) {
    return (Array::check_(a) || py::array_t<float, 0>::check_(a)) &&
           a.attr("flags").attr("aligned").cast<bool>() && a.dtype().attr("isnative").cast<bool>();
}

struct Layer {
    std::optional<RGB> color;
    double strength;
    std::optional<Column> weight;
    double reference;
    std::optional<Column> field;
    double center, sigma;
    std::optional<Bounds> bounds;
    bool logarithmic;

    // A negative or overflowing coefficient requests NumPy replay so Python
    // can report the field name and the offending physical quantity.
    bool add(Index i, RGB& emission, double& opacity, bool& valid) const {
        double coefficient = strength;
        if (weight) {
            const double w = (*weight)(i);
            if (!std::isfinite(w)) {
                valid = false;
                return true;
            }
            if (w < 0) return false;
            const double scale = w / reference;
            if (!std::isfinite(scale)) return false;
            coefficient *= !color && logarithmic ? std::log1p(scale) / std::log(2.0) : scale;
            if (!std::isfinite(coefficient)) return false;
        }
        if (field) {
            const double x = (*field)(i);
            if (!std::isfinite(x)) {
                // Missing velocity in a zero-mass cell still counts as vacuum.
                if (coefficient != 0) valid = false;
                return true;
            }
            if (bounds) {
                if (x < (*bounds)[0] || x >= (*bounds)[1]) return true;
            } else {
                if (logarithmic && x <= 0) return true;
                const double delta = (logarithmic ? std::log10(x) - center : x - center) / sigma;
                coefficient *= std::exp(-0.5 * (delta * delta));
            }
        }
        if (color) {
            for (int k = 0; k < 3; ++k) emission[k] += coefficient * (*color)[k];
        } else {
            opacity += coefficient;
        }
        return true;
    }
};

std::optional<py::tuple> volume_coefficients(const Array& lengths, const std::vector<Response>& responses) {
    if (lengths.ndim() != 1) throw py::value_error("Expected a vector of path lengths.");
    if (!supported(lengths)) return std::nullopt;
    const Index n = lengths.size();
    std::vector<Layer> layers;
    layers.reserve(responses.size());
    for (const auto& [color, strength, weight, reference, field, center, sigma, bounds, log] : responses) {
        if ((weight && !supported(*weight)) || (field && !supported(*field))) return std::nullopt;
        if (!(strength >= 0 && std::isfinite(strength) && reference > 0 && std::isfinite(reference)))
            throw py::value_error("Expected nonnegative strength and a positive reference.");
        if (color)
            for (double c : *color)
                if (!(c >= 0 && c <= 1)) throw py::value_error("Expected RGB values in [0,1].");
        if (bounds) {
            if (!(std::isfinite((*bounds)[0]) && std::isfinite((*bounds)[1]) && (*bounds)[0] < (*bounds)[1]))
                throw py::value_error("Expected increasing finite window bounds.");
        } else if (field && !(std::isfinite(center) && (!log || center > 0) && sigma > 0 && std::isfinite(sigma))) {
            throw py::value_error("Expected a finite Gaussian center and positive width.");
        }
        Layer layer{color, strength, {}, reference, {}, center, sigma, bounds, log};
        if (weight) layer.weight.emplace(*weight, n, true);
        if (field) layer.field.emplace(*field, n, true);
        if (field && !bounds && log) layer.center = std::log10(center);
        layers.push_back(layer);
    }
    Array emission({n, Index{3}}), opacity(n), usable(n);
    const auto dl = lengths.unchecked<1>();
    auto rgb = emission.mutable_unchecked<2>();
    auto alpha = opacity.mutable_unchecked<1>(), path = usable.mutable_unchecked<1>();
    int replay = 0, invalid = 0;
    {
        py::gil_scoped_release release;
        #pragma omp parallel for if(n >= 32768) schedule(static) reduction(|:replay,invalid)
        for (Index i = 0; i < n; ++i) {
            if (!(dl(i) > 0 && std::isfinite(dl(i)))) invalid = 1;
            RGB value{};
            double a = 0;
            bool valid = true;
            for (const auto& layer : layers)
                if (!layer.add(i, value, a, valid)) replay = 1;
            if (!std::isfinite(a)) replay = 1;
            for (int k = 0; k < 3; ++k) {
                if (!std::isfinite(value[k])) replay = 1;
                rgb(i, k) = valid ? value[k] : 0;
            }
            alpha(i) = valid ? a : 0;
            path(i) = valid ? dl(i) : 0;
        }
    }
    if (invalid) throw py::value_error("Expected positive finite path lengths.");
    if (replay) return std::nullopt;
    return py::make_tuple(emission, opacity, usable);
}

}  // namespace

void register_transfer(py::module_& m) {
    m.def("volume_coefficients", &volume_coefficients,
          "Return per-segment emission, grey opacity and usable length, or None for NumPy replay.",
          py::arg("lengths").noconvert(), py::arg("responses").noconvert());
}

}  // namespace measurements
