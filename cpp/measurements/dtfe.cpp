// Locate points in a fixed physical Delaunay tessellation and return linear basis weights.
#include "measurements/kernels.hpp"

#include <pybind11/numpy.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <vector>

namespace py = pybind11;

namespace measurements {
namespace {

using Index = py::ssize_t;
using Values = py::array_t<double, py::array::c_style>;
using Point = std::array<double, 3>;
constexpr double infinity = std::numeric_limits<double>::infinity();
constexpr double tolerance = 256 * std::numeric_limits<double>::epsilon();

void check(const Values& data, int ndim) {
    if (data.ndim() != ndim || data.shape(ndim - 1) != 3 ||
        !data.attr("flags").attr("aligned").cast<bool>() ||
        !data.dtype().attr("isnative").cast<bool>())
        throw py::value_error("Expected an aligned, native array of xyz coordinates.");
}

Point difference(const Point& a, const Point& b) {
    return {a[0] - b[0], a[1] - b[1], a[2] - b[2]};
}

Point cross(const Point& a, const Point& b) {
    return {a[1] * b[2] - a[2] * b[1],
            a[2] * b[0] - a[0] * b[2],
            a[0] * b[1] - a[1] * b[0]};
}

double dot(const Point& a, const Point& b) {
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
}

struct Box {
    Point lo{infinity, infinity, infinity};
    Point hi{-infinity, -infinity, -infinity};

    void include(const Point& p) {
        for (int k = 0; k < 3; ++k) {
            lo[k] = std::min(lo[k], p[k]);
            hi[k] = std::max(hi[k], p[k]);
        }
    }

    bool contains(const Point& p) const {
        for (int k = 0; k < 3; ++k)
            if (p[k] < lo[k] - tolerance || p[k] > hi[k] + tolerance) return false;
        return true;
    }
};

struct Tetrahedron {
    Box box;
    Point origin;
    std::array<Point, 3> gradient;

    explicit Tetrahedron(const double* xyz) {
        std::array<Point, 4> corners;
        for (Point& p : corners) {
            for (double& value : p) {
                value = *xyz++;
                if (!std::isfinite(value)) throw std::invalid_argument("Nonfinite DTFE corner.");
            }
            box.include(p);
        }
        origin = corners[3];
        const auto a = difference(corners[0], origin);
        const auto b = difference(corners[1], origin);
        const auto c = difference(corners[2], origin);
        gradient = {cross(b, c), cross(c, a), cross(a, b)};
        const double det = dot(a, gradient[0]);
        if (!std::isfinite(det) || det == 0.) throw std::invalid_argument("Unresolved DTFE tetrahedron.");
        for (Point& row : gradient) {
            for (double& value : row) {
                value /= det;
                if (!std::isfinite(value)) throw std::invalid_argument("Unresolved DTFE transform.");
            }
        }
    }

    bool evaluate(const Point& p, double* output) const {
        if (!box.contains(p)) return false;
        const Point d = difference(p, origin);
        std::array<double, 4> weights;
        double last = 1.;
        for (int i = 0; i < 3; ++i) {
            weights[i] = dot(d, gradient[i]);
            last -= weights[i];
        }
        weights[3] = last;
        double sum = 0.;
        for (double& w : weights) {
            if (!(w >= -tolerance && w <= 1. + tolerance)) return false;
            if (w <= tolerance) w = 0.;
            sum += w;
        }
        for (int i = 0; i < 4; ++i) output[i] = weights[i] / sum;
        return true;
    }
};

struct Node {
    Box box;
    Index begin, end;
    Index left = -1, right = -1;
};

class DelaunayLocator {
    std::vector<Tetrahedron> cells_;
    std::vector<Index> order_;
    std::vector<Node> nodes_;

    Index build(Index begin, Index end) {
        Node node{Box{}, begin, end};
        for (Index i = begin; i < end; ++i) {
            const auto& box = cells_[order_[i]].box;
            node.box.include(box.lo);
            node.box.include(box.hi);
        }
        if (end - begin > 12) {
            const Point span = difference(node.box.hi, node.box.lo);
            const auto axis = std::max_element(span.begin(), span.end()) - span.begin();
            const Index mid = begin + (end - begin) / 2;
            std::nth_element(order_.begin() + begin, order_.begin() + mid, order_.begin() + end,
                [&](Index i, Index j) {
                    const auto& a = cells_[i].box;
                    const auto& b = cells_[j].box;
                    return 0.5 * a.lo[axis] + 0.5 * a.hi[axis] < 0.5 * b.lo[axis] + 0.5 * b.hi[axis];
                });
            node.left = build(begin, mid);
            node.right = build(mid, end);
        }
        nodes_.push_back(node);
        return static_cast<Index>(nodes_.size()) - 1;
    }

    Index find(Index id, const Point& p, double* weights) const {
        const Node& node = nodes_[id];
        if (!node.box.contains(p)) return -1;
        if (node.left >= 0) {
            const Index row = find(node.left, p, weights);
            if (row >= 0) return row;
            return find(node.right, p, weights);
        }
        for (Index i = node.begin; i < node.end; ++i) {
            const Index j = order_[i];
            if (cells_[j].evaluate(p, weights)) return j;
        }
        return -1;
    }

public:
    explicit DelaunayLocator(const Values& tetra) {
        check(tetra, 3);
        if (tetra.shape(1) != 4 || !tetra.shape(0))
            throw py::value_error("Supply at least one tetrahedron with four corners.");
        const Index count = tetra.shape(0);
        const double* xyz = tetra.data();
        py::gil_scoped_release release;
        cells_.reserve(count);
        for (Index i = 0; i < count; ++i) cells_.emplace_back(xyz + 12 * i);
        order_.resize(count);
        std::iota(order_.begin(), order_.end(), Index(0));
        build(0, count);
    }

    py::tuple locate(const Values& points) const {
        check(points, 2);
        const Index n = points.shape(0);
        auto xyz = points.unchecked<2>();
        py::array_t<Index> indices(n);
        py::array_t<double> weights({n, Index(4)});
        Index* ids = indices.mutable_data();
        double* out = weights.mutable_data();
        int invalid = 0;
        {
            py::gil_scoped_release release;
            #pragma omp parallel for schedule(static) if(n >= 4096) reduction(|:invalid)
            for (Index i = 0; i < n; ++i) {
                Point p{xyz(i, 0), xyz(i, 1), xyz(i, 2)};
                if (!std::isfinite(p[0]) || !std::isfinite(p[1]) || !std::isfinite(p[2])) {
                    invalid = 1;
                    continue;
                }
                ids[i] = find(static_cast<Index>(nodes_.size()) - 1, p, out + 4 * i);
                if (ids[i] < 0) std::fill_n(out + 4 * i, 4, 0.);
            }
        }
        if (invalid) throw py::value_error("Nonfinite DTFE query.");
        return py::make_tuple(indices, weights);
    }
};

}  // namespace

void register_dtfe(py::module_& m) {
    py::class_<DelaunayLocator>(m, "DelaunayLocator")
        .def(py::init<const Values&>(), py::arg("tetra").noconvert())
        .def("locate", &DelaunayLocator::locate, py::arg("points").noconvert());
}

}  // namespace measurements
