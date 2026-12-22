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

// Recover both product residuals and the roundoff of adding the two sides
// of a jump. No tolerance is applied to the final comparison.
double boundary_difference(double q, double below, double above) {
    Mass combined;
    combined.add(below);
    combined.add(above);
    const double target = q * combined.sum, scaled = 100 * below;
    return ((target - scaled) + (std::fma(q, combined.sum, -target) - std::fma(100., below, -scaled))) +
           q * combined.correction;
}

struct Interval {
    // Each row describes the CDF at a knot and the linear density on its right.
    Mass ending, partial, left, right;
    double cumulative = 0;
};

struct Distribution {
    std::vector<Piece> pieces;
    std::vector<double> knots, prefix;
    std::vector<Interval> table;
    double total = 0;

    void tabulate(Index count) {
        // Sparse profiles usually span only a few neighboring knots. Cap
        // work on densely overlapping ramps and retain the direct search.
        double budget = 8. * count;
        table.assign(knots.size(), Interval{});
        for (const auto& p : pieces) {
            const auto first = std::lower_bound(knots.begin(), knots.end(), p.lo);
            const auto last = std::lower_bound(first, knots.end(), p.hi);
            budget += 1.5 * count - (last - first);
            if (budget < 0) {
                table.clear();
                return;
            }
            table[last - knots.begin()].ending.add(p.a + p.b);
            double f = 0;
            for (auto it = first; it < last; ++it) {
                auto& row = table[it - knots.begin()];
                const double g = p.fraction(*(it + 1));
                row.partial.add(f * ((2 - f) * p.a + f * p.b));
                row.left.add((g - f) * p.weight(f));
                row.right.add((g - f) * p.weight(g));
                f = g;
            }
        }
        Mass finished;
        for (auto& row : table) {
            finished.add(row.ending.sum);
            finished.add(row.ending.correction);
            row.partial.add(finished.sum);
            row.partial.add(finished.correction);
            row.cumulative = row.partial.value();
        }
    }

    void prepare(bool discrete, Index count) {
        knots.clear();
        prefix.clear();
        table.clear();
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
            if (count >= 8 && pieces.size() >= 8) tabulate(count);
        }
        total = accumulated.value();
    }

    double cumulative(std::size_t i) const {
        if (!prefix.empty()) return prefix[i];
        if (!table.empty()) return table[i].cumulative;
        Mass sum;
        for (const auto& p : pieces) sum.add(p.cumulative(knots[i]));
        return sum.value();
    }

    double tail(std::size_t i) const {
        Mass sum;
        if (!prefix.empty()) {
            for (++i; i < pieces.size(); ++i) sum.add(pieces[i].a + pieces[i].b);
        } else {
            for (const auto& p : pieces) {
                if (knots[i] >= p.hi) continue;
                const double f = p.fraction(knots[i]);
                sum.add((1 - f) * ((1 - f) * p.a + (1 + f) * p.b));
            }
        }
        return sum.value();
    }

    double quantile(double q) const {
        if (pieces.empty()) return std::numeric_limits<double>::quiet_NaN();
        if (q == 0) return prefix.empty() ? knots.front() : pieces.front().lo;
        if (q == 100) return prefix.empty() ? knots.back() : pieces.back().hi;
        // Locate the first knot reaching the target, retaining the mass
        // left to integrate from the previous knot.
        const double target = q * total;
        std::size_t start = 0, end = prefix.empty() ? knots.size() : prefix.size();
        double remain = 0;
        bool exact = false;
        while (start < end) {
            const auto i = start + (end - start) / 2;
            const double below = cumulative(i);
            double diff = target - 100 * below;
            if (std::abs(diff) <= 4 * std::numeric_limits<double>::epsilon() * target)
                diff = boundary_difference(q, below, tail(i));
            if (diff > 0) {
                start = i + 1;
                remain = diff / 100;
            } else {
                end = i;
                exact = diff == 0;
            }
        }
        if (!prefix.empty()) return pieces[std::min(end, pieces.size() - 1)].lo;
        if (end == knots.size()) return knots.back();
        if (!end || exact) return knots[end];
        const double lo = knots[end - 1], hi = knots[end];
        Mass left, right;
        if (!table.empty()) {
            const auto& row = table[end - 1];
            left = row.left;
            right = row.right;
        } else {
            for (const auto& p : pieces) {
                if (p.lo > lo || p.hi < hi) continue;
                const double f = p.fraction(lo), g = p.fraction(hi);
                left.add((g - f) * p.weight(f));
                right.add((g - f) * p.weight(g));
            }
        }
        const double mass = left.value() + right.value();
        if (remain >= mass) return hi;
        if (remain <= 0) return lo;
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
            dist.prepare(discrete, count);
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
