// Locate points in a fixed physical Delaunay tessellation and return linear basis weights.
#include "measurements/kernels.hpp"

#include <pybind11/numpy.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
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

bool barycentric(const Point& d, const std::array<Point, 3>& gradient, double* output) {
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
        return barycentric(difference(p, origin), gradient, output);
    }
};

struct Node {
    Box box;
    Index begin, end;
    Index left = -1, right = -1;
};

template<class Locate>
py::tuple locate_batch(const Values& points, Index width, Locate locate) {
    check(points, 2);
    const Index n = points.shape(0);
    auto xyz = points.unchecked<2>();
    // Finite meshes return a tetrahedron row. Periodic meshes return its
    // four physical owners directly and need no separate owner table.
    auto indices = width == 1 ? py::array_t<Index>(n) : py::array_t<Index>({n, width});
    py::array_t<double> weights({n, Index(4)});
    Index* ids = indices.mutable_data();
    double* out = weights.mutable_data();
    int invalid = 0;
    {
        py::gil_scoped_release release;
        #pragma omp parallel for schedule(static) if(n >= 4096) reduction(|:invalid)
        for (Index i = 0; i < n; ++i) {
            const Point p{xyz(i, 0), xyz(i, 1), xyz(i, 2)};
            if (!std::isfinite(p[0]) || !std::isfinite(p[1]) || !std::isfinite(p[2])) {
                invalid = 1;
                continue;
            }
            if (!locate(p, ids + width * i, out + 4 * i)) {
                std::fill_n(ids + width * i, width, Index(-1));
                std::fill_n(out + 4 * i, 4, 0.);
            }
        }
    }
    if (invalid) throw py::value_error("Nonfinite DTFE query.");
    return py::make_tuple(indices, weights);
}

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
        return locate_batch(points, 1, [this](const Point& p, Index* ids, double* weights) {
            *ids = find(static_cast<Index>(nodes_.size()) - 1, p, weights);
            return *ids >= 0;
        });
    }
};

using Code = std::uint32_t;
using Keys = py::array_t<Code, py::array::c_style>;
using Corners = std::array<Point, 4>;

// A key from the tessellator is site + N * image. Move the three image
// bits to the low end once, so a lookup never divides by the site count.
struct PeriodicCell {
    std::array<Code, 4> vertices;
    Code shift = 0;
};

struct Entry {
    PeriodicCell cell;
    // These approximate centers only determine tree order. Containment
    // tests always use bounds accumulated from double precision positions.
    std::array<float, 3> center;
};

class PeriodicDelaunayLocator {
    Point side_;
    std::vector<Point> sites_;
    std::vector<double> volumes_;
    std::vector<PeriodicCell> cells_;
    std::vector<Node> nodes_;

    Corners corners(const PeriodicCell& cell) const {
        Corners result;
        for (int j = 0; j < 4; ++j) {
            const Code code = cell.vertices[j];
            const Point& site = sites_[code >> 3];
            for (int k = 0; k < 3; ++k) {
                const Code bit = 4u >> k;
                const int offset = int(bool(code & bit)) - int(bool(cell.shift & bit));
                result[j][k] = site[k] + offset * side_[k];
            }
        }
        return result;
    }

    void append(const Code* key, std::vector<Entry>& entries) {
        PeriodicCell cell;
        const Code count = static_cast<Code>(sites_.size());
        Code common = 7;
        for (int j = 0; j < 4; ++j) {
            const Code image = key[j] / count;
            if (image > 7) throw std::invalid_argument("Invalid DTFE image key.");
            common &= image;
            cell.vertices[j] = ((key[j] % count) << 3) | image;
        }
        if (common) throw std::invalid_argument("Expected canonical DTFE image offsets.");
        const auto v = corners(cell);
        const double det = dot(difference(v[1], v[0]),
                               cross(difference(v[2], v[0]), difference(v[3], v[0])));
        if (!std::isfinite(det) || det == 0.) throw std::invalid_argument("Unresolved DTFE tetrahedron.");
        for (Code vertex : cell.vertices) volumes_[vertex >> 3] += std::abs(det) / 24.;

        Box box;
        for (const auto& p : v) box.include(p);
        Code crossing = 0;
        for (int k = 0; k < 3; ++k)
            if (box.hi[k] > side_[k]) crossing |= 4u >> k;
        // Enumerate only subsets of the crossed axes, including the original.
        for (Code shift = crossing; ; shift = (shift - 1) & crossing) {
            cell.shift = shift;
            Entry entry{cell, {}};
            for (int k = 0; k < 3; ++k) {
                const double offset = (shift & (4u >> k)) ? side_[k] : 0.;
                entry.center[k] = static_cast<float>((box.lo[k] + box.hi[k]) * 0.5 - offset);
            }
            entries.push_back(entry);
            if (!shift) break;
        }
    }

    Index build(std::vector<Entry>& entries, Index begin, Index end, int axis) {
        Node node{Box{}, begin, end};
        if (end - begin <= 8) {
            for (Index i = begin; i < end; ++i) {
                const auto& cell = entries[i].cell;
                cells_.push_back(cell);
                for (const auto& p : corners(cell)) node.box.include(p);
            }
        } else {
            const Index mid = begin + (end - begin) / 2;
            std::nth_element(entries.begin() + begin, entries.begin() + mid, entries.begin() + end,
                [axis](const Entry& a, const Entry& b) { return a.center[axis] < b.center[axis]; });
            node.left = build(entries, begin, mid, (axis + 1) % 3);
            node.right = build(entries, mid, end, (axis + 1) % 3);
            for (Index child : {node.left, node.right}) {
                node.box.include(nodes_[child].box.lo);
                node.box.include(nodes_[child].box.hi);
            }
        }
        nodes_.push_back(node);
        return static_cast<Index>(nodes_.size()) - 1;
    }

    bool find(Index id, const Point& p, Index* ids, double* weights) const {
        const Node& node = nodes_[id];
        if (!node.box.contains(p)) return false;
        if (node.left >= 0)
            return find(node.left, p, ids, weights) || find(node.right, p, ids, weights);
        for (Index i = node.begin; i < node.end; ++i) {
            const auto& cell = cells_[i];
            const auto v = corners(cell);
            Box bounds;
            for (const auto& vertex : v) bounds.include(vertex);
            if (!bounds.contains(p)) continue;
            const Point a = difference(v[0], v[3]);
            const Point b = difference(v[1], v[3]);
            const Point c = difference(v[2], v[3]);
            std::array<Point, 3> gradient{cross(b, c), cross(c, a), cross(a, b)};
            const double det = dot(a, gradient[0]);
            if (det == 0.) continue;
            for (auto& row : gradient)
                for (double& value : row) value /= det;
            if (!barycentric(difference(p, v[3]), gradient, weights)) continue;
            for (int j = 0; j < 4; ++j) ids[j] = cell.vertices[j] >> 3;
            return true;
        }
        return false;
    }

public:
    PeriodicDelaunayLocator(const Values& sites, const Values& side, const Keys& keys) {
        check(sites, 2);
        check(side, 1);
        if (keys.ndim() != 2) throw py::value_error("Expected a matrix of DTFE keys.");
        const Index count = sites.shape(0), n = keys.shape(0);
        if (count <= 0 || count > (Index(1) << 29) || keys.shape(1) != 4 ||
            !n || !keys.attr("flags").attr("aligned").cast<bool>() ||
            !keys.dtype().attr("isnative").cast<bool>())
            throw py::value_error("Expected sites and aligned native uint32 DTFE keys with four corners.");
        const double* xyz = sites.data();
        const Code* packed = keys.data();
        std::copy_n(side.data(), 3, side_.begin());
        py::gil_scoped_release release;
        for (double s : side_)
            if (!(s > 0.) || !std::isfinite(s)) throw std::invalid_argument("Invalid DTFE period.");
        sites_.resize(count);
        volumes_.resize(count);
        for (auto& site : sites_) {
            for (int k = 0; k < 3; ++k) {
                site[k] = *xyz++;
                if (!(site[k] >= 0. && site[k] < side_[k]))
                    throw std::invalid_argument("DTFE site outside the normalized period.");
            }
        }
        std::vector<Entry> entries;
        entries.reserve(n + n / 4);
        for (Index i = 0; i < n; ++i) append(packed + 4 * i, entries);
        cells_.reserve(entries.size());
        nodes_.reserve(entries.size() / 2 + 1);
        build(entries, 0, static_cast<Index>(entries.size()), 0);
    }

    py::array_t<double> volumes() const {
        py::array_t<double> result(volumes_.size());
        std::copy(volumes_.begin(), volumes_.end(), result.mutable_data());
        return result;
    }

    py::tuple locate(const Values& points) const {
        return locate_batch(points, 4, [this](const Point& p, Index* ids, double* weights) {
            return find(static_cast<Index>(nodes_.size()) - 1, p, ids, weights);
        });
    }
};

}  // namespace

void register_dtfe(py::module_& m) {
    py::class_<DelaunayLocator>(m, "DelaunayLocator")
        .def(py::init<const Values&>(), py::arg("tetra").noconvert())
        .def("locate", &DelaunayLocator::locate, py::arg("points").noconvert());
    py::class_<PeriodicDelaunayLocator>(m, "PeriodicDelaunayLocator")
        .def(py::init<const Values&, const Values&, const Keys&>(),
             py::arg("sites").noconvert(), py::arg("side").noconvert(), py::arg("keys").noconvert())
        .def_property_readonly("volumes", &PeriodicDelaunayLocator::volumes)
        .def("locate", &PeriodicDelaunayLocator::locate, py::arg("points").noconvert());
}

}  // namespace measurements
