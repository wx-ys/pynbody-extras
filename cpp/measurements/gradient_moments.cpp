// Affine Voronoi fields sampled at points or integrated along ordered chords.
#include "measurements/kernels.hpp"

#include <pybind11/numpy.h>
#include <pybind11/stl.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <optional>
#include <tuple>
#include <utility>

namespace py = pybind11;

namespace measurements {
namespace {

using Index = py::ssize_t;
using Array = py::array_t<double, 0>;
using Optional = std::optional<Array>;
using Model = std::tuple<Array, Optional, Optional>;
using Vector = decltype(std::declval<const Array&>().unchecked<1>());
using Matrix = decltype(std::declval<const Array&>().unchecked<2>());
using Point = std::array<double, 3>;
constexpr double infinity = std::numeric_limits<double>::infinity();

bool readable(const py::array& a, Index rows, Index width = 0) {
    if (a.ndim() != (width ? 2 : 1) || a.shape(0) != rows || (width && a.shape(1) != width))
        throw py::value_error("Expected matching site and segment buffers for gradient reconstruction.");
    return a.attr("flags").attr("aligned").cast<bool>() && a.dtype().attr("isnative").cast<bool>();
}

bool readable_model(const std::optional<Model>& model, Index n) {
    if (!model) return true;
    const auto& [gradient, offset, bounds] = *model;
    return readable(gradient, n, 3) && (!offset || readable(*offset, n, 3)) &&
           (!bounds || readable(*bounds, n, 2));
}

struct Profile {
    double center, slope = 0, lo = -infinity, hi = infinity;

    double at(double t) const {
        return std::clamp(center + slope * t, lo, hi);
    }

    void cuts(double* points, int& count) const {
        if (slope == 0) return;
        for (double bound : {lo, hi}) {
            if (!std::isfinite(bound)) continue;
            const double t = (bound - center) / slope;
            if (t > -1 && t < 1) points[count++] = t;
        }
    }
};

struct Field {
    std::optional<Matrix> gradient, offset, bounds;

    explicit Field(const std::optional<Model>& model) {
        if (!model) return;
        const auto& [g, o, b] = *model;
        gradient.emplace(g.unchecked<2>());
        if (o) offset.emplace(o->unchecked<2>());
        if (b) bounds.emplace(b->unchecked<2>());
    }

    Profile profile(Index id, double value, const Point& delta, const Point& direction, double half) const {
        Profile p{value};
        if (!gradient) return p;
        Point shift, rate;
        for (int k = 0; k < 3; ++k) {
            const double g = (*gradient)(id, k);
            shift[k] = g * (delta[k] - (offset ? (*offset)(id, k) : 0));
            rate[k] = g * direction[k];
        }
        // NumPy's contiguous three-component einsum groups the even lanes.
        p.center += (shift[0] + shift[2]) + shift[1];
        p.slope = ((rate[0] + rate[2]) + rate[1]) * half;
        if (bounds) {
            p.lo = (*bounds)(id, 0);
            p.hi = (*bounds)(id, 1);
        }
        return p;
    }
};

// Both factors are affine between crossings. Integrating their product
// requires the cross term even if no limiter intersects this chord.
void integrate(const Profile& f, Profile w, double half, double& numerator, double& total) {
    w.lo = std::max(w.lo, 0.0);
    w.hi = std::max(w.hi, 0.0);
    double points[5];  // two bounds per field and the far endpoint
    int count = 0;
    f.cuts(points, count);
    w.cuts(points, count);
    for (int i = 1; i < count; ++i)
        for (int j = i; j > 0 && points[j] < points[j - 1]; --j)
            std::swap(points[j], points[j - 1]);
    points[count++] = 1;
    double left = -1, f0 = f.at(left), w0 = w.at(left);
    numerator = total = 0;
    for (int i = 0; i < count; ++i) {
        const double right = points[i], f1 = f.at(right), w1 = w.at(right);
        const double width = (right - left) * half;
        total += width * (w0 + w1) / 2;
        numerator += width * (f0 * (2 * w0 + w1) + f1 * (w0 + 2 * w1)) / 6;
        left = right;
        f0 = f1;
        w0 = w1;
    }
}

py::object evaluate(const Array& sites, const Optional& side, const py::array& ids,
                    const py::array& xyz, const Array& sample, const std::optional<Model>& model,
                    const Optional& direction, const Optional& lengths, const Optional& weights,
                    const std::optional<Model>& weight_model) {
    if (sites.ndim() != 2 || ids.ndim() != 1 || (weight_model && !weights))
        throw py::value_error("Expected sites, segment IDs and values for each reconstructed field.");
    const Index n = sites.shape(0), m = ids.shape(0);
    if (!py::array_t<Index, 0>::check_(ids) || !Array::check_(xyz) ||
        !readable(sites, n, 3) || (side && !readable(*side, 3)) || !readable(ids, m) ||
        !readable(xyz, m, 3) || !readable(sample, m) || !readable_model(model, n) ||
        (direction && !readable(*direction, m, 3)) || (lengths && !readable(*lengths, m)) ||
        (weights && !readable(*weights, m)) || !readable_model(weight_model, n))
        return py::none();

    Point box{};
    if (side) {
        for (int k = 0; k < 3; ++k) {
            box[k] = side->at(k);
            if (!(box[k] > 0 && std::isfinite(box[k])))
                throw py::value_error("Expected three finite positive box lengths.");
        }
    }
    const auto centers = sites.unchecked<2>(), mid = xyz.unchecked<double, 2>();
    const auto cells = ids.unchecked<Index, 1>();
    const auto values = sample.unchecked<1>();
    const Field field(model), weight(weight_model);
    std::optional<Matrix> rays;
    std::optional<Vector> span, mass;
    if (direction) rays.emplace(direction->unchecked<2>());
    if (lengths) span.emplace(lengths->unchecked<1>());
    if (weights) mass.emplace(weights->unchecked<1>());
    Array result(m), path(lengths ? m : 0);
    auto out = result.mutable_unchecked<1>(), total = path.mutable_unchecked<1>();
    int invalid = 0, replay = 0;
    {
        py::gil_scoped_release release;
        #pragma omp parallel for if(m >= 32768) schedule(static) reduction(|:invalid,replay)
        for (Index i = 0; i < m; ++i) {
            const Index id = cells(i);
            const double length = span ? (*span)(i) : 0;
            if (id < 0 || id >= n || !(length >= 0 && std::isfinite(length))) {
                invalid = 1;
                continue;
            }
            const double value = values(i), scale = mass ? (*mass)(i) : 1;
            if (!std::isfinite(value) || !std::isfinite(scale)) {
                if (span) out(i) = total(i) = 0;
                else if (std::isnan(value)) out(i) = value;
                else replay = 1;  // NumPy handles clipping an infinite sample.
                continue;
            }
            Point delta, unit{};
            for (int k = 0; k < 3; ++k) {
                delta[k] = mid(i, k) - centers(id, k);
                // Translate the generator image before applying the reference offset.
                if (box[k]) {
                    const volatile double image = std::floor(delta[k] / box[k] + 0.5) * box[k];
                    delta[k] -= image;
                }
                if (rays) unit[k] = (*rays)(i, k);
            }
            const double half = length * 0.5;
            const Profile f = field.profile(id, value, delta, unit, half);
            if (!std::isfinite(f.center) || !std::isfinite(f.slope) || !(f.lo <= f.hi)) {
                replay = 1;
                continue;
            }
            if (!span) {
                out(i) = f.at(0);
            } else if (!mass && !field.bounds) {
                out(i) = f.center * length;
                total(i) = length;
            } else {
                const Profile w = weight.profile(id, scale, delta, unit, half);
                if (!std::isfinite(w.center) || !std::isfinite(w.slope) || !(w.lo <= w.hi)) {
                    replay = 1;
                    continue;
                }
                integrate(f, w, half, out(i), total(i));
            }
        }
    }
    if (invalid) throw py::value_error("Expected valid site IDs and finite nonnegative chord lengths.");
    if (replay) return py::none();
    if (lengths) return py::make_tuple(result, path);
    return result;
}

}  // namespace

void register_gradient_moments(py::module_& m) {
    m.def("gradient_sample", [](const Array& sites, const Optional& side, const py::array& ids,
                                const py::array& xyz, const Array& sample, const Model& model) {
        return evaluate(sites, side, ids, xyz, sample, model, {}, {}, {}, {});
    }, "Sample a local affine field, or return None for NumPy replay.",
        py::arg("sites").noconvert(), py::arg("side").noconvert(), py::arg("ids").noconvert(),
        py::arg("xyz").noconvert(), py::arg("sample").noconvert(), py::arg("model").noconvert());
    m.def("gradient_moments", [](const Array& sites, const Optional& side, const py::array& ids,
                                 const py::array& mid, const Array& direction, const Array& lengths,
                                 const Array& sample, const std::optional<Model>& model,
                                 const Optional& weights, const std::optional<Model>& weight_model) {
        return evaluate(sites, side, ids, mid, sample, model, direction, lengths, weights, weight_model);
    }, "Integrate clamped affine fields and positive weights, or return None for NumPy replay.",
        py::arg("sites").noconvert(), py::arg("side").noconvert(), py::arg("ids").noconvert(),
        py::arg("mid").noconvert(), py::arg("direction").noconvert(), py::arg("lengths").noconvert(),
        py::arg("sample").noconvert(), py::arg("model").noconvert(),
        py::arg("weights").noconvert(), py::arg("weight_model").noconvert());
}

}  // namespace measurements
