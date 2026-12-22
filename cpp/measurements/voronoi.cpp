// Exact nearest-site bisector tracing, sharing the public SciPy spatial order.
#include "measurements/kernels.hpp"

#include <pybind11/numpy.h>
#include <pybind11/stl.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <exception>
#include <limits>
#include <optional>
#include <stdexcept>
#include <vector>

namespace py = pybind11;

namespace measurements {
namespace {

using Index = py::ssize_t;
using Indices = py::array_t<Index, 0>;
using Array = py::array_t<double, 0>;
using Point = std::array<double, 3>;
constexpr double inf = std::numeric_limits<double>::infinity();
constexpr double eps = std::numeric_limits<double>::epsilon();

bool readable(const py::array& a) {
    return a.attr("flags").attr("aligned").cast<bool>() && a.dtype().attr("isnative").cast<bool>();
}

Point operator-(const Point& a, const Point& b) {
    return {a[0] - b[0], a[1] - b[1], a[2] - b[2]};
}

double dot(const Point& a, const Point& b) {
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
}

struct Site {
    Point pos;
    Index id;
};

struct Nearest {
    Site site{};
    double r2 = inf;
    bool tied = false;
};

struct Bounds {
    Point low{inf, inf, inf}, high{-inf, -inf, -inf};

    void include(const Point& a, const Point& b) {
        for (int k = 0; k < 3; ++k) {
            low[k] = std::min(low[k], a[k]);
            high[k] = std::max(high[k], b[k]);
        }
    }

    template<bool Periodic>
    double lower_bound(const Point& p, const Point& side) const {
        double r2 = 0;
        for (int k = 0; k < 3; ++k) {
            const double a = low[k] - p[k], b = p[k] - high[k];
            double d = std::max(0.0, std::max(a, b));
            if constexpr (Periodic) d = std::min(d, side[k] + std::min(a, b));
            r2 += d * d;
        }
        return r2;
    }
};

struct Interval {
    Site left, right;
    double lo, hi;
};

struct Chord {
    Index id;
    double length;
};

class VoronoiIndex {
    // Copy generator coordinates once, preserving both original IDs and
    // locality from cKDTree.indices. The compact bounds work for *any*
    // permutation and need no knowledge of SciPy's private node layout.
    std::vector<Site> sites;
    std::vector<Bounds> bounds;
    Index leaves = 1;
    Point side{};
    bool periodic;

    void build(Index node, Index first, Index stop) {
        if (node >= leaves) {
            for (Index i = first; i < stop; ++i) bounds[node].include(sites[i].pos, sites[i].pos);
            return;
        }
        const Index mid = first + (stop - first) / 2;
        build(2 * node, first, mid);
        build(2 * node + 1, mid, stop);
        for (Index child : {2 * node, 2 * node + 1})
            bounds[node].include(bounds[child].low, bounds[child].high);
    }

    template<bool Periodic>
    void search(Index node, Index first, Index stop, const Point& p, Nearest& best) const {
        if (node >= leaves) {
            for (Index i = first; i < stop; ++i) {
                double r2 = 0;
                for (int k = 0; k < 3; ++k) {
                    double d = std::abs(sites[i].pos[k] - p[k]);
                    if constexpr (Periodic) d = std::min(d, side[k] - d);
                    r2 += d * d;
                }
                if (r2 < best.r2) {
                    best.tied = best.r2 <= r2 * (1 + 32 * eps);
                    best.r2 = r2;
                    best.site = sites[i];
                } else if (r2 <= best.r2 * (1 + 32 * eps)) {
                    best.tied = true;
                }
            }
            return;
        }
        const Index mid = first + (stop - first) / 2;
        const Index left = 2 * node, right = left + 1;
        const double a = bounds[left].lower_bound<Periodic>(p, side);
        const double b = bounds[right].lower_bound<Periodic>(p, side);
        // Visit the closer bound first. Only discard a child after checking
        // the updated best radius, keeping a margin for rounding and ties.
        if (a <= b) {
            if (a <= best.r2 * (1 + 64 * eps)) search<Periodic>(left, first, mid, p, best);
            if (b <= best.r2 * (1 + 64 * eps)) search<Periodic>(right, mid, stop, p, best);
        } else {
            if (b <= best.r2 * (1 + 64 * eps)) search<Periodic>(right, mid, stop, p, best);
            if (a <= best.r2 * (1 + 64 * eps)) search<Periodic>(left, first, mid, p, best);
        }
    }

    template<bool Periodic>
    Nearest nearest(const Point& p) const {
        Point wrapped = p;
        if constexpr (Periodic) {
            for (int k = 0; k < 3; ++k) {
                wrapped[k] = std::fmod(p[k], side[k]);
                if (wrapped[k] < 0) wrapped[k] += side[k];
            }
        }
        Nearest best;
        search<Periodic>(1, 0, static_cast<Index>(sites.size()), wrapped, best);
        if (!std::isfinite(best.r2))
            throw std::invalid_argument("Unresolved generator distances. Recenter or rescale the coordinates.");
        if constexpr (Periodic) {
            for (int k = 0; k < 3; ++k) {
                auto& x = best.site.pos[k];
                x += std::nearbyint((p[k] - x) / side[k]) * side[k];
            }
        }
        return best;
    }

    template<bool Periodic>
    bool trace_one(const Point& a, const Point& b, double& distance, std::vector<Chord>& hits,
                   std::atomic<Index>& transitions) const {
        const Point delta = b - a;
        distance = std::sqrt(dot(delta, delta));
        if (!(distance > 0 && std::isfinite(distance)))
            throw std::invalid_argument("Ray endpoints must be distinct with finite separation.");
        if constexpr (Periodic)
            for (int k = 0; k < 3; ++k)
                if (std::abs(delta[k]) / side[k] > 1e6)
                    throw std::invalid_argument("Too many periodic repeats in a single ray.");
        auto first = nearest<Periodic>(a), last = nearest<Periodic>(b);
        // The owner of a path lying on a face depends on SciPy's tie order.
        if (first.tied || last.tied) return false;
        const bool changed = first.site.pos != last.site.pos;
        first.site.pos = first.site.pos - a;
        last.site.pos = last.site.pos - a;
        std::vector<Interval> pending;
        if (changed) pending.push_back({first.site, last.site, 0, 1});
        double entry = 0;
        Index current = first.site.id;
        Index inspected = 0;
        auto close = [&](double t) {
            if (t > entry) hits.push_back({current, (t - entry) * distance});
            entry = t;
        };
        // Traverse the split tree with a local stack, visiting the near half
        // first. Only final bisectors change the current cell.
        while (!pending.empty()) {
            if (++inspected == 256) {
                if (transitions.fetch_add(inspected, std::memory_order_relaxed) >= 8000000)
                    throw std::invalid_argument("Too many Voronoi segments. Reduce batch_size or split the ray.");
                inspected = 0;
            }
            const auto span = pending.back();
            pending.pop_back();
            const auto& u = span.left.pos;
            const auto& v = span.right.pos;
            const auto d = v - u;
            Point midpoint;
            for (int k = 0; k < 3; ++k) midpoint[k] = u[k] + 0.5 * d[k];
            const double denom = dot(delta, d), numer = dot(midpoint, d);
            if (denom < 0 || !std::isfinite(denom) || !std::isfinite(numer)) return false;
            const double t = denom > 0 ? std::clamp(numer / denom, span.lo, span.hi) : span.hi;
            if (t > span.lo && t < span.hi) {
                Point offset, p;
                for (int k = 0; k < 3; ++k) {
                    offset[k] = t * delta[k];
                    p[k] = a[k] + offset[k];
                }
                auto mid = nearest<Periodic>(p).site;
                mid.pos = mid.pos - a;
                const auto du = u - offset, dv = v - offset, dw = mid.pos - offset;
                const double best = std::min(dot(du, du), dot(dv, dv));
                if (dot(dw, dw) < best * (1 - 8 * eps)) {
                    pending.push_back({mid, span.right, t, span.hi});
                    pending.push_back({span.left, mid, span.lo, t});
                    continue;
                }
            }
            close(t);
            current = span.right.id;
        }
        if (transitions.fetch_add(inspected, std::memory_order_relaxed) + inspected > 8000000)
            throw std::invalid_argument("Too many Voronoi segments. Reduce batch_size or split the ray.");
        close(1.0);
        return true;
    }

public:
    VoronoiIndex(const Array& positions, const Indices& order, const std::optional<Array>& box)
        : periodic(box.has_value()) {
        if (positions.ndim() != 2 || positions.shape(1) != 3 || !positions.shape(0) ||
            order.ndim() != 1 || positions.shape(0) != order.size() ||
            !readable(positions) || !readable(order))
            throw py::value_error("Expected aligned nonempty (N,3) generators and N indices");
        if (box) {
            if (box->ndim() != 1 || box->size() != 3 || !readable(*box))
                throw py::value_error("Expected three aligned box lengths");
            const auto extent = box->unchecked<1>();
            for (int k = 0; k < 3; ++k) {
                side[k] = extent(k);
                if (!(side[k] > 0 && std::isfinite(side[k])))
                    throw py::value_error("Expected positive finite box lengths");
            }
        }
        const auto xyz = positions.unchecked<2>();
        const auto ids = order.unchecked<1>();
        const Index n = order.size();
        py::gil_scoped_release release;
        sites.reserve(n);
        std::vector<unsigned char> seen(n);
        for (Index i = 0; i < n; ++i) {
            const auto id = ids(i);
            if (id < 0 || id >= n || seen[id]) throw std::invalid_argument("Expected a permutation of site IDs");
            seen[id] = 1;
            const Point p{xyz(id, 0), xyz(id, 1), xyz(id, 2)};
            for (int k = 0; k < 3; ++k)
                if (!std::isfinite(p[k]) || (box && (p[k] < 0 || p[k] >= side[k])))
                    throw std::invalid_argument("Expected finite generators inside the fundamental box");
            sites.push_back({p, id});
        }
        while ((n - 1) / leaves >= 16) leaves *= 2;
        bounds.resize(2 * leaves);
        build(1, 0, n);
    }

    std::optional<py::tuple> trace(const Array& start, const Array& end) const {
        if (start.ndim() != 2 || end.ndim() != 2 || start.shape(1) != 3 ||
            end.shape(1) != 3 || start.shape(0) != end.shape(0))
            throw py::value_error("Supply matching (N, 3) Voronoi ray endpoints.");
        if (!readable(start) || !readable(end)) return std::nullopt;
        const auto a = start.unchecked<2>(), b = end.unchecked<2>();
        const Index n = start.shape(0);
        Array distances(n);
        auto distance = distances.mutable_unchecked<1>();
        std::vector<std::vector<Chord>> hits(n);
        std::atomic<Index> transitions{0};
        std::atomic<bool> replay{false};
        std::exception_ptr failure;
        {
            py::gil_scoped_release release;
            #pragma omp parallel for if(n >= 256) schedule(dynamic, 32)
            for (Index i = 0; i < n; ++i) {
                if (replay.load(std::memory_order_relaxed)) continue;
                try {
                    const Point left{a(i, 0), a(i, 1), a(i, 2)}, right{b(i, 0), b(i, 1), b(i, 2)};
                    const bool resolved = periodic
                        ? trace_one<true>(left, right, distance(i), hits[i], transitions)
                        : trace_one<false>(left, right, distance(i), hits[i], transitions);
                    if (!resolved) replay.store(true, std::memory_order_relaxed);
                } catch (...) {
                    #pragma omp critical(voronoi_failure)
                    {
                        if (!failure) failure = std::current_exception();
                    }
                    replay.store(true, std::memory_order_relaxed);
                }
            }
            if (failure) std::rethrow_exception(failure);
        }
        if (replay) return std::nullopt;
        Indices offsets(n + 1);
        auto offset = offsets.mutable_unchecked<1>();
        offset(0) = 0;
        for (Index i = 0; i < n; ++i) offset(i + 1) = offset(i) + static_cast<Index>(hits[i].size());
        Indices ids(offset(n));
        Array lengths(offset(n));
        auto out = ids.mutable_unchecked<1>();
        auto path = lengths.mutable_unchecked<1>();
        {
            py::gil_scoped_release release;
            Index j = 0;
            for (const auto& row : hits) {
                for (const auto& hit : row) {
                    out(j) = hit.id;
                    path(j++) = hit.length;
                }
            }
        }
        return py::make_tuple(ids, lengths, offsets, distances);
    }
};

}  // namespace

void register_voronoi(py::module_& m) {
    py::class_<VoronoiIndex>(m, "VoronoiIndex")
        .def(py::init<const Array&, const Indices&, const std::optional<Array>&>(),
             py::arg("positions").noconvert(), py::arg("order").noconvert(), py::arg("boxsize").noconvert())
        .def("trace", &VoronoiIndex::trace, "Trace near-to-far site IDs and lengths, or return None for SciPy replay.",
             py::arg("start").noconvert(), py::arg("end").noconvert());
}

}  // namespace measurements
