#include "measurements/column.hpp"
#include "measurements/kernels.hpp"

#include <pybind11/numpy.h>
#include <pybind11/stl.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <optional>
#include <stdexcept>
#include <vector>

namespace py = pybind11;

namespace measurements {
namespace {

using Index = py::ssize_t;
using Array = py::array_t<double, 0>;
using Groups = py::array_t<Index, 0>;

bool aligned(const py::array& a) {
    return a.attr("flags").attr("aligned").cast<bool>() && a.dtype().attr("isnative").cast<bool>();
}

// Match NumPy's positive-divisor remainder, including the second wrap used
// before the periodic cKDTree query (a tiny negative can round up to width).
double mod(double x, double width) {
    const double r = std::fmod(x, width);
    return r < 0 ? r + width : r;
}

double wrapped(double x, double width) {
    return mod(mod(x, width), width);
}

struct Candidate {
    Index index;
    double squared;
};

struct Axis {
    double lower, width, pad;
    std::vector<double> centre, target;
    std::vector<Candidate> candidates;

    bool prepare(const Array& edges, bool periodic) {
        const auto e = edges.unchecked<1>();
        lower = e(0);
        const double upper = e(edges.size() - 1);
        width = upper - lower;
        if (!std::isfinite(width)) return false;
        // Allow for rounding of search endpoints and the two coordinate wraps.
        pad = 16 * std::numeric_limits<double>::epsilon() *
              std::max({std::abs(lower), std::abs(upper), width});
        for (Index i = 1; i < edges.size(); ++i) {
            if (!(e(i) > e(i - 1))) throw std::invalid_argument("Expected increasing cell edges");
            const double c = (e(i - 1) + e(i)) / 2;
            if (!std::isfinite(c)) return false;
            centre.push_back(c);
            target.push_back(periodic ? wrapped(c, width) : c);
        }
        return true;
    }

    void select(double x, double radius, bool periodic) {
        candidates.clear();
        if (periodic) x = lower + mod(x - lower, width);
        const double p = periodic ? wrapped(x, width) : x;
        // Traverse cell indices in order. Split at the seam and never revisit
        // a centre, even when the support is wider than the periodic box.
        auto next = centre.begin();
        auto interval = [&](double middle, double span) {
            auto begin = std::lower_bound(next, centre.end(), middle - span);
            next = std::upper_bound(begin, centre.end(), middle + span);
            for (auto it = begin; it != next; ++it) {
                const Index j = it - centre.begin();
                double d = p - target[j];
                if (periodic) {
                    const volatile double shift = width * std::nearbyint(d / width);
                    d -= shift;
                }
                candidates.push_back({j, d * d});
            }
        };
        if (periodic && radius + pad >= width / 2) {
            interval(lower, width + pad);
        } else {
            if (periodic && x + radius + pad >= lower + width) interval(x - width, radius + pad);
            interval(x, radius + pad);
            if (periodic && x - radius - pad <= lower) interval(x + width, radius + pad);
        }
    }
};

// Keep the operation order of CubicSplineKernel.value(d / h, 1.0) and
// _sph_scatter.kernel_weights. Projected samples come directly from pynbody.
struct Spline {
    const double* samples;
    Index count;
    double h, scale;

    double operator()(double squared) const {
        const double q = std::sqrt(squared) / h;
        if (q >= 2) return 0;
        if (samples) {
            const auto j = static_cast<Index>((q * q / 4) * count);
            return j < count ? samples[j] / scale : 0;
        }
        double f;
        if (q < 1) {
            const volatile double a = 1.5 * (q * q);
            const volatile double b = 0.75 * (q * q * q);
            f = (1 - a) + b;
        } else {
            const double t = 2 - q;
            f = 0.25 * (t * t * t);
        }
        return (f / 3.14159265358979323846) / scale;
    }
};

template <typename Visit>
void walk(const std::array<Axis, 3>& axes, Index ny, Index nz, const Spline& kernel,
          const double* measure, Visit visit) {
    for (auto x : axes[0].candidates) {
        for (auto y : axes[1].candidates) {
            const Index offset = (x.index * ny + y.index) * nz;
            const double xy = x.squared + y.squared;
            for (auto z : axes[2].candidates) {
                const double w = kernel(xy + z.squared);
                const Index cell = offset + z.index;
                if (w > 0) visit(cell, w * measure[cell]);
            }
        }
    }
}

std::optional<py::tuple> sph_deposit(
    const std::vector<py::array>& columns, const py::array& h, const std::vector<Array>& edges,
    const Array& measure, bool periodic, const py::array& values, const std::optional<py::array>& weights,
    const std::optional<Array>& projected, const std::optional<Groups>& group) {
    const Index dim = measure.ndim(), n = h.size();
    if ((dim != 2 && dim != 3) || columns.size() != static_cast<std::size_t>(dim) ||
        edges.size() != columns.size() || (dim == 2) != projected.has_value())
        throw py::value_error("Expected two projected or three spatial axes");
    if (h.ndim() != 1 || (values.ndim() != 1 && values.ndim() != 2) || values.shape(0) != n ||
        (weights && (weights->ndim() != 1 || weights->size() != n)) ||
        (group && (group->ndim() != 1 || group->size() != n)))
        throw py::value_error("Expected aligned particle fields");
    if (projected && (projected->ndim() != 1 || !projected->size()))
        throw py::value_error("Expected a projected sample vector");
    if (!aligned(values) || !aligned(h) || !aligned(measure) || !(measure.flags() & py::array::c_style) ||
        (weights && !aligned(*weights)) || (group && !aligned(*group)) ||
        (projected && (!aligned(*projected) || !(projected->flags() & py::array::c_style))))
        return std::nullopt;
    std::array<Axis, 3> axes;
    std::vector<Column> coordinates;
    coordinates.reserve(dim);
    for (Index k = 0; k < dim; ++k) {
        const auto& edge = edges[k];
        const auto& coord = columns[k];
        if (coord.ndim() != 1 || coord.size() != n || edge.ndim() != 1 || edge.size() < 2 ||
            measure.shape(k) != edge.size() - 1)
            throw py::value_error("Grid and particle shapes do not match");
        if (!aligned(coord) || !aligned(edge) || !axes[k].prepare(edge, periodic)) return std::nullopt;
        coordinates.emplace_back(coord, n, true);
    }
    if (dim == 2) axes[2].candidates.push_back({0, 0});
    const Index cells = measure.size(), ny = measure.shape(1), nz = dim == 2 ? 1 : measure.shape(2);
    const Column smoothing(h, n, true), field(values, n, false, true);
    const Column weight = weights ? Column(*weights, n, true) : smoothing;
    const Index components = field.width;
    constexpr Index max_elements = std::numeric_limits<Index>::max() / sizeof(double);
    if (components > max_elements / cells) throw py::value_error("Grid output too large");
    std::vector<Index> shape{cells};
    if (values.ndim() == 2) shape.push_back(components);
    Array total(shape);
    Array norm(cells);
    double* sums = total.mutable_data();
    double* normal = norm.mutable_data();
    std::vector<Index> missing;
    Spline kernel{projected ? projected->data() : nullptr, projected ? projected->size() : 0, 0, 0};
    {
        py::gil_scoped_release release;
        std::fill_n(sums, cells * components, 0.0);
        std::fill_n(normal, cells, 0.0);
        for (Index i = 0; i < n; ++i) {
            if (group && *group->data(i) < 0) continue;
            kernel.h = smoothing(i);
            if (!(kernel.h > 0 && std::isfinite(kernel.h)))
                throw std::invalid_argument("Expected finite positive smoothing lengths");
            kernel.scale = dim == 2 ? kernel.h * kernel.h : std::pow(kernel.h, 3.0);
            if (!(kernel.scale > 0 && std::isfinite(kernel.scale))) return std::nullopt;
            for (Index k = 0; k < dim; ++k) {
                const double p = coordinates[k](i);
                if (!std::isfinite(p) || !std::isfinite(p - axes[k].lower)) return std::nullopt;
                axes[k].select(p, 2 * kernel.h, periodic);
            }
            // Two passes bound scratch space by the sum of axis lengths even
            // when a single particle covers the entire grid.
            double sum = 0;
            bool sampled = false;
            walk(axes, ny, nz, kernel, measure.data(), [&](Index, double w) {
                sampled = true;
                sum += w;
            });
            if (!sampled) {
                missing.push_back(i);
                continue;
            }
            // Underflow after multiplying by cell volume is not a missing
            // centre. Leave exceptional normalization to the reference.
            if (!(sum > 0 && std::isfinite(sum))) return std::nullopt;
            const double mass = weights ? weight(i) : 1.0;
            bool replay = false;
            walk(axes, ny, nz, kernel, measure.data(), [&](Index cell, double w) {
                const double factor = (w / sum) * mass;
                normal[cell] += factor;
                for (Index j = 0; j < components; ++j) {
                    const volatile double term = field(i, j) * factor;
                    double& updated = sums[cell * components + j];
                    updated += term;
                    // Cubic powers can round differently in NumPy. Replay
                    // severe signed cancellation, including an exact zero.
                    if (dim == 3 && std::abs(updated) < 1e-9 * std::abs(term)) replay = true;
                }
            });
            if (replay) return std::nullopt;
        }
    }
    return py::make_tuple(total, norm, Groups(missing.size(), missing.data()));
}

}  // namespace

void register_deposition(py::module_& m) {
    m.attr("sph_deposit_float32") = true;
    m.def("sph_deposit", &sph_deposit,
          "Normalize rectilinear centre quadrature per particle, returning the indices needing CIC.",
          py::arg("columns").noconvert(), py::arg("h").noconvert(), py::arg("edges").noconvert(),
          py::arg("measure").noconvert(), py::arg("periodic"), py::arg("values").noconvert(),
          py::arg("weights").noconvert(), py::arg("projected").noconvert(), py::arg("group").noconvert());
}

}  // namespace measurements
