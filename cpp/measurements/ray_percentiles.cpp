// Invert the cumulative positive path measure of a piecewise linear field.
#include "measurements/column.hpp"
#include "measurements/kernels.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <vector>

namespace py = pybind11;

namespace measurements {
namespace {

using Index = py::ssize_t;

// Neumaier summation for nonnegative masses. Roundoff at a jump can
// otherwise move the inverse to the next atom after cell subdivision.
struct Mass {
    double sum = 0, correction = 0;
    void add(double x) {
        const double next = sum + x;
        correction += sum >= x ? (sum - next) + x : (x - next) + sum;
        sum = next;
    }
    double value() const { return sum + correction; }
};

struct Piece {
    double lo, hi, a, b;  // Endpoint weights include the physical length of this piece.

    double fraction(double x) const {
        if (x <= lo) return 0;
        if (x >= hi) return 1;
        if (std::isfinite(hi - lo)) return (x - lo) / (hi - lo);
        return (0.5 * x - 0.5 * lo) / (0.5 * hi - 0.5 * lo);
    }

    double weight(double t) const { return (1 - t) * a + t * b; }

    // Twice the partial integral. Flat pieces contribute an atom at lo.
    double cumulative(double x) const {
        if (x >= hi) return a + b;
        const double t = fraction(x);
        return t * ((2 - t) * a + t * b);
    }
};

struct Distribution {
    std::vector<Piece> pieces;
    std::vector<double> knots, prefix;
    double total = 0;

    void prepare(bool discrete) {
        knots.clear();
        prefix.clear();
        Mass accumulated;
        if (discrete) {
            std::sort(pieces.begin(), pieces.end(),
                      [](const Piece& a, const Piece& b) { return a.lo < b.lo; });
            for (const auto& p : pieces) {
                accumulated.add(p.a + p.b);
                prefix.push_back(accumulated.value());
            }
        } else {
            for (const auto& p : pieces) {
                accumulated.add(p.a + p.b);
                knots.push_back(p.lo);
                knots.push_back(p.hi);
            }
            std::sort(knots.begin(), knots.end());
            knots.erase(std::unique(knots.begin(), knots.end()), knots.end());
        }
        total = accumulated.value();
    }

    double quantile(double q) const {
        if (pieces.empty()) return std::numeric_limits<double>::quiet_NaN();
        // Multiplying first preserves exact boundaries such as 7 out of 100.
        const double target = q * total / 100;
        if (!prefix.empty()) {
            if (q == 100) return pieces.back().hi;
            const auto pos = std::lower_bound(prefix.begin(), prefix.end(), target);
            return pos == prefix.end() ? pieces.back().hi : pieces[pos - prefix.begin()].lo;
        }
        if (q == 0) return knots.front();
        if (q == 100) return knots.back();
        // Locate the first knot that reaches the requested mass, including jumps.
        const auto end = std::lower_bound(knots.begin(), knots.end(), target, [&](double x, double mass) {
            Mass sum;
            for (const auto& p : pieces) sum.add(p.cumulative(x));
            return sum.value() < mass;
        });
        if (end == knots.begin()) return *end;
        if (end == knots.end()) return knots.back();
        const double lo = *(end - 1), hi = *end;
        Mass base, left, right;
        for (const auto& p : pieces) {
            base.add(p.cumulative(lo));
            if (p.lo > lo || p.hi < hi) continue;
            const double f = p.fraction(lo), g = p.fraction(hi);
            left.add((g - f) * p.weight(f));
            right.add((g - f) * p.weight(g));
        }
        const double remain = target - base.value();
        if (remain <= 0) return lo;
        const double mass = left.value() + right.value();
        if (remain >= mass) return hi;
        // Normalize within this interval before squaring tiny endpoint
        // weights. The discriminant is a convex combination of squares.
        const double a = left.value() / mass, b = right.value() / mass;
        const double u = remain / mass;
        if (u == 0) return lo;
        const double t = std::min(1., u / (a + std::sqrt((1 - u) * a * a + u * b * b)));
        if (lo < 0 && hi > 0) return (1 - t) * lo + t * hi;
        // Interpolate relative to a nearby endpoint to preserve monotonicity
        // when only a few representable values lie between the knots.
        return t <= 0.5 ? lo + t * (hi - lo) : hi - (1 - t) * (hi - lo);
    }
};

py::array_t<double> ray_percentiles(const py::array& left, const py::array& right,
                                    const py::array& first, const py::array& last,
                                    const py::array& offsets, const py::array& levels) {
    const Index n = left.size(), rays = offsets.size() - 1, count = levels.size();
    const Column x(left, n, true), y(right, n, true), w(first, n, true), v(last, n, true);
    const Column q(levels, count, true);
    if (offsets.ndim() != 1 || rays < 0 || !py::array_t<Index, 0>::check_(offsets) ||
        !offsets.attr("flags").attr("aligned").cast<bool>() || !offsets.dtype().attr("isnative").cast<bool>())
        throw py::value_error("Expected aligned intp ray offsets.");
    const auto row = offsets.unchecked<Index, 1>();
    if (row(0) != 0 || row(rays) != n) throw py::value_error("Invalid ray endpoints.");
    for (Index r = 0; r < rays; ++r)
        if (row(r) > row(r + 1)) throw py::value_error("Expected nondecreasing offsets.");
    for (Index k = 0; k < count; ++k)
        if (!(q(k) >= 0 && q(k) <= 100)) throw py::value_error("Expected percentiles in [0, 100].");
    py::array_t<double> result({count, rays});
    auto out = result.mutable_unchecked<2>();
    {
        py::gil_scoped_release release;
        Distribution dist;
        for (Index r = 0; r < rays; ++r) {
            dist.pieces.clear();
            double peak = 0;
            bool discrete = true;
            for (Index i = row(r); i < row(r + 1); ++i) {
                Piece p{x(i), y(i), w(i), v(i)};
                if (!std::isfinite(p.lo) || !std::isfinite(p.hi) ||
                    !std::isfinite(p.a) || !std::isfinite(p.b) ||
                    p.a < 0 || p.b < 0 || !(p.a > 0 || p.b > 0)) continue;
                if (p.lo > p.hi) {
                    std::swap(p.lo, p.hi);
                    std::swap(p.a, p.b);
                }
                peak = std::max({peak, p.a, p.b});
                discrete = discrete && p.lo == p.hi;
                dist.pieces.push_back(p);
            }
            // Power-of-two scaling preserves exact jumps at percentile boundaries.
            if (peak > 0) {
                const int shift = -std::ilogb(peak);
                for (auto& p : dist.pieces) {
                    p.a = std::scalbn(p.a, shift);
                    p.b = std::scalbn(p.b, shift);
                }
            }
            dist.prepare(discrete);
            for (Index k = 0; k < count; ++k) out(k, r) = dist.quantile(q(k));
        }
    }
    return result;
}

}  // namespace

void register_ray_percentiles(py::module_& m) {
    m.def("ray_percentiles", &ray_percentiles, "Invert positive path measures at multiple percentiles.",
          py::arg("left").noconvert(), py::arg("right").noconvert(), py::arg("first").noconvert(),
          py::arg("last").noconvert(), py::arg("offsets").noconvert(), py::arg("levels").noconvert());
}

}  // namespace measurements
