// Exact six-dimensional nearest neighbours for many local whitening transforms.
// The index owns its points and metrics. Each call borrows only the query batch.
#include "measurements/kernels.hpp"

#include <pybind11/numpy.h>
#include <pybind11/stl.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <optional>
#include <stdexcept>
#include <utility>
#include <vector>
#ifdef _OPENMP
#include <omp.h>
#endif

namespace measurements {
namespace {
namespace py = pybind11;
using Index = py::ssize_t;
using Array = py::array_t<double, py::array::c_style | py::array::forcecast>;
using Indices = py::array_t<Index, py::array::c_style>;
using Vector = std::array<double, 6>;
using Hit = std::pair<double, Index>;

template<class A>
void align(A& a) {
    if (!a.attr("flags").attr("aligned").template cast<bool>())
        a = a.attr("copy")().template cast<A>();
}

void check_points(Array& x) {
    if (x.ndim() != 2 || x.shape(1) != 6)
        throw py::value_error("Expected phase-space coordinates (N, 6)");
    align(x);
    for (Index i = 0; i < x.size(); ++i)
        if (!std::isfinite(x.data()[i]))
            throw py::value_error("Non-finite phase-space coordinate");
}

struct Point {
    Vector x;
    Index row;
};

struct Node {
    Vector low, high;
    Index begin, end;
    Index left = 0, right = 0;
};

struct Metric {
    double t[6][6]{};
    Vector diagonal{}, projected{};

    explicit Metric(const double* transform) {
        // T is the inverse Cholesky factor. Recover C = inv(T) inv(T)^t
        // to bound the projection of an ellipsoid on each coordinate.
        double lower[6][6]{}, cov[6][6]{};
        for (int i = 0; i < 6; ++i) {
            for (int j = 0; j < 6; ++j) {
                double x = transform[6*i+j];
                if (!std::isfinite(x) || (i == j && x <= 0) || (j > i && x != 0))
                    throw py::value_error("Expected a finite lower triangular whitening transform");
                t[i][j] = x;
            }
            for (int j = 0; j <= i; ++j) {
                double x = i == j ? 1. : 0.;
                for (int m = j; m < i; ++m) x -= t[i][m]*lower[m][j];
                lower[i][j] = x / t[i][i];
            }
            for (int j = 0; j <= i; ++j) {
                for (int m = 0; m <= j; ++m) cov[i][j] += lower[i][m]*lower[j][m];
                cov[j][i] = cov[i][j];
            }
            if (!std::isfinite(cov[i][i]) || cov[i][i] <= 0)
                throw py::value_error("Metric scale is outside floating-point range");
        }
        // For correlation R and s_i = sum_j |R_ij|, diag(s) - R is
        // positive semidefinite. Inverting the inequality gives a separable
        // lower bound on squared distance, exact for a diagonal metric.
        for (int i = 0; i < 6; ++i) {
            double sum = 0;
            for (int j = 0; j < 6; ++j)
                sum += std::abs(cov[i][j])/std::sqrt(cov[i][i])/std::sqrt(cov[j][j]);
            projected[i] = (1. - 1e-10) / cov[i][i];
            diagonal[i] = projected[i] / sum;
        }
    }

    double bound(const Node& cell, const double* q) const {
        double total = 0, axis = 0;
        for (int i = 0; i < 6; ++i) {
            double d = std::max(0., std::max(cell.low[i]-q[i], q[i]-cell.high[i]));
            total += d*d*diagonal[i];
            axis = std::max(axis, d*d*projected[i]);
        }
        return std::max(total, axis);
    }

    double distance2(const Point& p, const double* q) const {
        Vector delta;
        for (int i = 0; i < 6; ++i) delta[i] = p.x[i]-q[i];
        double result = 0;
        for (int i = 0; i < 6; ++i) {
            double y = 0;
            for (int j = 0; j <= i; ++j) y += t[i][j]*delta[j];
            result += y*y;
        }
        return std::isfinite(result) ? result : std::numeric_limits<double>::infinity();
    }
};

class Tree {
    std::vector<Point> points;
    std::vector<Metric> metrics;
    std::vector<Node> nodes;

    Index build(Index begin, Index end) {
        Index id = static_cast<Index>(nodes.size());
        Node box{points[begin].x, points[begin].x, begin, end};
        for (Index j = begin+1; j < end; ++j) {
            for (int i = 0; i < 6; ++i) {
                box.low[i] = std::min(box.low[i], points[j].x[i]);
                box.high[i] = std::max(box.high[i], points[j].x[i]);
            }
        }
        nodes.push_back(box);
        if (end - begin > 20) {
            int a = 0;
            for (int i = 1; i < 6; ++i)
                if (box.high[i] - box.low[i] > box.high[a] - box.low[a]) a = i;
            Index mid = begin + (end-begin)/2;
            std::nth_element(points.begin()+begin, points.begin()+mid, points.begin()+end,
                             [a](const Point& u, const Point& v) { return u.x[a] < v.x[a]; });
            Index left = build(begin, mid);
            Index right = build(mid, end);
            nodes[id].left = left;
            nodes[id].right = right;
        }
        return id;
    }

    void search(Index id, const Metric& metric, const double* q, Index exclude,
                Hit* heap, Index k, Index& size) const {
        const auto& node = nodes[id];
        if (node.left) {
            Index near_id = node.left, far_id = node.right;
            double a = metric.bound(nodes[near_id], q), b = metric.bound(nodes[far_id], q);
            if (a > b) {
                std::swap(a, b);
                std::swap(near_id, far_id);
            }
            if (size < k || a <= heap[0].first)
                search(near_id, metric, q, exclude, heap, k, size);
            if (size < k || b <= heap[0].first)
                search(far_id, metric, q, exclude, heap, k, size);
            return;
        }
        for (Index i = node.begin; i < node.end; ++i) {
            const Point& p = points[i];
            if (p.row == exclude) continue;
            Hit candidate{metric.distance2(p, q), p.row};
            if (size == k) {
                if (candidate >= heap[0]) continue;
                std::pop_heap(heap, heap + size);
                --size;
            }
            heap[size++] = candidate;
            std::push_heap(heap, heap + size);
        }
    }

public:
    Tree(Array x, Array transforms) {
        check_points(x);
        if (!x.shape(0) || transforms.ndim() != 3 || !transforms.shape(0) ||
            transforms.shape(1) != 6 || transforms.shape(2) != 6)
            throw py::value_error("Expected sources and whitening transforms (L, 6, 6)");
        align(transforms);
        metrics.reserve(transforms.shape(0));
        for (Index i = 0; i < transforms.shape(0); ++i)
            metrics.emplace_back(transforms.data() + 36*i);
        const Index n = x.shape(0);
        const double* source = x.data();
        py::gil_scoped_release release;
        points.resize(n);
        for (Index i = 0; i < n; ++i) {
            std::copy_n(source + 6*i, 6, points[i].x.begin());
            points[i].row = i;
        }
        build(0, n);
    }

    py::tuple query(Array q, std::optional<Indices> exclude, Indices cells, Index k, int workers) const {
        check_points(q);
        Index n = q.shape(0), count = static_cast<Index>(points.size());
        if (k <= 0 || k > count - int(exclude.has_value()) || workers <= 0 ||
            cells.ndim() != 1 || cells.size() != n ||
            (exclude && (exclude->ndim() != 1 || exclude->size() != n)))
            throw py::value_error("Invalid phase-space query dimensions, rank or workers");
        align(cells);
        if (exclude) align(*exclude);
        const Index* skip = exclude ? exclude->data() : nullptr;
        const Index* label = cells.data();
        for (Index i = 0; i < n; ++i)
            if (label[i] < 0 || label[i] >= static_cast<Index>(metrics.size()) ||
                (skip && (skip[i] < 0 || skip[i] >= count)))
                throw py::value_error("Cell or excluded source index out of range");
        if (n > std::numeric_limits<Index>::max() / k / Index(sizeof(Hit)))
            throw py::value_error("Neighbour batch is too large");
        int threads = 1;
#ifdef _OPENMP
        threads = static_cast<int>(std::max<Index>(1, std::min<Index>(n, std::min(workers, omp_get_max_threads()))));
#endif
        Array distance({n, k});
        Indices rows({n, k});
        double* d = distance.mutable_data();
        Index* out = rows.mutable_data();
        const double* probes = q.data();
        {
            py::gil_scoped_release release;
            std::vector<Hit> storage(k*threads);
            #pragma omp parallel for schedule(dynamic, 32) num_threads(threads) if(threads > 1)
            for (Index i = 0; i < n; ++i) {
                Hit* heap = storage.data();
#ifdef _OPENMP
                heap += k*omp_get_thread_num();
#endif
                Index size = 0;
                search(0, metrics[label[i]], probes+6*i, skip ? skip[i] : -1, heap, k, size);
                std::sort_heap(heap, heap + k);
                for (Index j = 0; j < k; ++j) {
                    d[i*k+j] = heap[j].first;
                    out[i*k+j] = heap[j].second;
                }
            }
        }
        return py::make_tuple(distance, rows);
    }
};
}  // namespace

void register_phase_space(py::module_& m) {
    py::class_<Tree>(m, "_PhaseSpaceTree")
        .def(py::init<Array, Array>())
        .def("query", &Tree::query);
}
}  // namespace measurements
