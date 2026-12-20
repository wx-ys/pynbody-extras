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
using Indices = py::array_t<Index, 0>;
using Point = std::array<double, 3>;
constexpr double inf = std::numeric_limits<double>::infinity();
constexpr double margin = 64 * std::numeric_limits<double>::epsilon();

struct Bounds {
    Point low{inf, inf, inf}, high{-inf, -inf, -inf};

    bool empty() const { return low[0] > high[0]; }

    void include(const Point& a, const Point& b) {
        for (int k = 0; k < 3; ++k) {
            low[k] = std::min(low[k], a[k]);
            high[k] = std::max(high[k], b[k]);
        }
    }

    bool overlaps(const Point& point, double box, double radius) const {
        for (int k = 0; k < 3; ++k) {
            const double a = low[k] - point[k], b = point[k] - high[k];
            if (std::max(a, b) > radius && (!box || box + std::min(a, b) > radius))
                return false;
        }
        return true;
    }
};

// The upstream spatial order is a permutation of particle IDs. Build bounds on
// contiguous ranges in that order so no private KDNode layout is required.
// Correctness is independent of the splitting convention and the permutation.
template<class Positions, class Order>
bool collect(const Positions& pos, const Order& order, std::vector<unsigned char>& unseen,
             double box, double link, Index minimum, Index* members, Index* offsets, Index& groups) {
    const Index n = pos.shape(0);
    const double link2 = link * link;
    const double radius = link * (1 + margin);
    auto point = [&](Index i) -> Point { return {pos(i, 0), pos(i, 1), pos(i, 2)}; };

    Index leaves = 1;
    while (leaves * 16 < n) leaves *= 2;
    std::vector<Bounds> bounds(2 * leaves);
    auto build = [&](auto& self, Index node, Index first, Index end) -> void {
        if (node >= leaves) {
            for (Index k = first; k < end; ++k) {
                if (!unseen[order(k)]) continue;
                const auto p = point(order(k));
                for (double x : p)
                    if (!std::isfinite(x) || (box && (x < 0 || x >= box)))
                        throw std::invalid_argument("Expected finite, wrapped particle coordinates");
                bounds[node].include(p, p);
            }
            return;
        }
        const Index mid = first + (end - first + 1) / 2;
        self(self, 2 * node, first, mid);
        self(self, 2 * node + 1, mid, end);
        for (Index child : {2 * node, 2 * node + 1})
            bounds[node].include(bounds[child].low, bounds[child].high);
    };
    build(build, 1, 0, n);

    // Remove newly reached particles from subsequent queries. Compact groups
    // need no complete graph, even when every position is identical.
    Index tail = 0;
    auto visit = [&](auto& self, Index node, Index first, Index end, const Point& center) -> bool {
        auto& cell = bounds[node];
        if (cell.empty() || !cell.overlaps(center, box, radius)) return true;
        if (node < leaves) {
            const Index mid = first + (end - first + 1) / 2;
            if (!self(self, 2 * node, first, mid, center) ||
                !self(self, 2 * node + 1, mid, end, center)) return false;
            if (bounds[2 * node].empty() && bounds[2 * node + 1].empty()) cell = Bounds{};
            return true;
        }
        bool remaining = false;
        for (Index k = first; k < end; ++k) {
            const Index j = order(k);
            if (!unseen[j]) continue;
            double r2 = 0;
            for (int d = 0; d < 3; ++d) {
                double dx = std::abs(pos(j, d) - center[d]);
                if (box) dx = std::min(dx, box - dx);
                r2 += dx * dx;
            }
            // cKDTree has its own rounding at the closed linking boundary.
            // Replay this level if it could change even one transitive edge.
            if (!std::isfinite(r2) || std::abs(r2 - link2) <= margin * link2) return false;
            if (r2 < link2) {
                members[tail++] = j;
                unseen[j] = 0;
            } else {
                remaining = true;
            }
        }
        if (!remaining) cell = Bounds{};
        return true;
    };

    offsets[0] = 0;
    for (Index seed = 0; seed < n; ++seed) {
        if (!unseen[seed]) continue;
        const Index start = tail;
        members[tail++] = seed;
        unseen[seed] = 0;
        for (Index head = start; head < tail && !bounds[1].empty(); ++head)
            if (!visit(visit, 1, 0, n, point(members[head]))) return false;
        if (tail - start >= minimum) offsets[++groups] = tail;
        else tail = start;
    }
    return true;
}

py::object clump_groups(const py::array_t<double, 0>& xyz, const Indices& order,
                        const std::optional<py::array_t<bool, 0>>& active,
                        std::optional<double> box_size, double link, Index minimum) {
    if (xyz.ndim() != 2 || xyz.shape(1) != 3 || order.ndim() != 1 || order.size() != xyz.shape(0) ||
        (active && (active->ndim() != 1 || active->size() != xyz.shape(0))))
        throw py::value_error("Expected (N,3) coordinates, N particle indices and an optional N-mask");
    if (minimum < 1 || !(link > 0 && std::isfinite(link)) ||
        (box_size && !(*box_size > 0 && std::isfinite(*box_size))))
        throw py::value_error("Expected a positive group size and positive finite lengths");
    if (!xyz.attr("flags").attr("aligned").cast<bool>() || !order.attr("flags").attr("aligned").cast<bool>() ||
        !std::isnormal(link * link) || (box_size && !std::isfinite(*box_size * *box_size)))
        return py::none();

    const Index n = xyz.shape(0);
    const auto pos = xyz.unchecked<2>();
    const auto permutation = order.unchecked<1>();
    Indices members(n), offsets(n / minimum + 1);
    Index* queue = members.mutable_data();
    Index* starts = offsets.mutable_data();
    Index groups = 0;
    {
        py::gil_scoped_release release;
        std::vector<unsigned char> unseen(n);
        const double max_coord = std::sqrt(std::numeric_limits<double>::max()) / 4;
        for (Index i = 0; i < n; ++i) {
            const Index j = permutation(i);
            if (j < 0 || j >= n || unseen[j])
                throw std::invalid_argument("Expected a permutation of particle indices");
            unseen[j] = 1;
            for (int d = 0; d < 3; ++d)
                if (std::abs(pos(i, d)) > max_coord) groups = -1;
        }
        if (active) {
            const auto mask = active->unchecked<1>();
            for (Index i = 0; i < n; ++i) unseen[i] = mask(i);
        }
        if (groups == 0 && !collect(pos, permutation, unseen, box_size.value_or(0.0), link, minimum,
                                    queue, starts, groups))
            groups = -1;
    }
    if (groups < 0) return py::none();
    return py::make_tuple(members[py::slice(0, starts[groups], 1)], offsets[py::slice(0, groups + 1, 1)]);
}

}  // namespace

void register_clumps(py::module_& m) {
    m.def("clump_groups", &clump_groups,
          "Return retained FoF groups as members and offsets, or None for SciPy replay.",
          py::arg("xyz").noconvert(), py::arg("order").noconvert(), py::arg("active").noconvert(),
          py::arg("box_size"), py::arg("link"), py::arg("minimum"));
}

}  // namespace measurements
