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
#include <queue>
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

double determinant(const Point& a, const Point& b, const Point& c) {
    return a[0] * (b[1] * c[2] - b[2] * c[1]) +
           a[1] * (b[2] * c[0] - b[0] * c[2]) +
           a[2] * (b[0] * c[1] - b[1] * c[0]);
}

struct Geometry {
    double volume;
    Point center;
    double radius;
};

struct Share {
    Index id;
    double weight;
};

// Keep the generator at the origin. Each incident face is an ordered
// polygon, and the cell is convex even when its generator is on a wall.
class Cell {
    using Polygon = std::vector<Point>;
    struct Face {
        Polygon vertices;
        Site owner;  // Opposing site relative to the generator, or id -1 on box walls.
    };
    std::vector<Face> faces;
    Polygon scratch;
    std::vector<Polygon> spare;
    double radius2 = 0;

    static Point crossing(const Point& inside, const Point& outside, double a, double b,
                          const Point& normal, double limit) {
        if (a == 0) return inside;
        Point p;
        int axis = 0;
        for (int k = 0; k < 3; ++k) {
            // Start at the closer endpoint, avoiding a subtraction of
            // nearly equal coordinates when the clipping fraction is near 1.
            p[k] = a < -b ? inside[k] + (outside[k] - inside[k]) * (a / (a - b))
                          : outside[k] + (inside[k] - outside[k]) * (b / (b - a));
            if (std::abs(normal[k]) > std::abs(normal[axis])) axis = k;
        }
        // Recover the coordinate best constrained by the bisector. This
        // also resolves an extremely thin slab inside a large initial box.
        const int j = (axis + 1) % 3, k = (axis + 2) % 3;
        p[axis] = (limit - p[j] * normal[j] - p[k] * normal[k]) / normal[axis];
        return p;
    }

    static void order_cap(Polygon& cap, const Point& normal) {
        // Project onto the coordinate plane with greatest area. The mean
        // of the cut vertices is inside the section, so angular order
        // gives its boundary. Coincident points only add zero-area edges.
        Point mean{};
        for (const auto& p : cap)
            for (int k = 0; k < 3; ++k) mean[k] += p[k];
        int axis = 0;
        for (int k = 0; k < 3; ++k) {
            mean[k] /= cap.size();
            if (std::abs(normal[k]) > std::abs(normal[axis])) axis = k;
        }
        const int i = (axis + 1) % 3, j = (axis + 2) % 3;
        // Small caps need only the polar half-plane and orientation, not
        // an inverse trigonometric function at every comparison.
        if (cap.size() > 16) {
            auto angle = [&](const Point& p) { return std::atan2(p[j] - mean[j], p[i] - mean[i]); };
            std::sort(cap.begin(), cap.end(), [&](const Point& p, const Point& q) { return angle(p) < angle(q); });
            return;
        }
        for (size_t n = 1; n < cap.size(); ++n) {
            const Point p = cap[n];
            const double x = p[i] - mean[i], y = p[j] - mean[j];
            const bool lower = y < 0 || (y == 0 && x < 0);
            size_t pos = n;
            while (pos) {
                const auto& q = cap[pos - 1];
                const double a = q[i] - mean[i], b = q[j] - mean[j];
                const bool below = b < 0 || (b == 0 && a < 0);
                if (lower == below ? x * b <= y * a : !lower) break;
                cap[pos] = q;
                --pos;
            }
            cap[pos] = p;
        }
    }

public:
    Cell(const Point& low, const Point& high) {
        faces.reserve(24);
        for (int k = 0; k < 3; ++k) {
            const int i = (k + 1) % 3, j = (k + 2) % 3;
            for (double wall : {low[k], high[k]}) {
                Point p = low;
                p[k] = wall;
                Polygon face(4, p);
                face[1][i] = face[2][i] = high[i];
                face[2][j] = face[3][j] = high[j];
                faces.push_back({std::move(face), {{}, -1}});
            }
            radius2 += std::max(low[k] * low[k], high[k] * high[k]);
        }
        if (!std::isfinite(radius2)) throw std::invalid_argument("Rescale the Voronoi bounds.");
    }

    double cutoff2() const { return 4 * radius2 * (1 + 64 * eps); }

    // A candidate site's squared distance minus that to the generator
    // is affine on the cell. It can win somewhere only if it can win at
    // a vertex. This tighter test also prunes elongated boundary cells.
    bool overlaps(const Bounds& box, const Point& origin) const {
        for (const auto& face : faces) {
            for (const auto& p : face.vertices) {
                double d2 = 0;
                for (int k = 0; k < 3; ++k) {
                    const double d = std::max({0.0, (box.low[k] - origin[k]) - p[k],
                                               p[k] - (box.high[k] - origin[k])});
                    d2 += d * d;
                }
                if (d2 <= dot(p, p) * (1 + 64 * eps)) return true;
            }
        }
        return false;
    }

    void clip(const Point& normal, double distance2, Index id) {
        const double limit = 0.5 * distance2;
        if (!(limit > 0 && std::isfinite(limit)))
            throw std::invalid_argument("Unresolved distance between Voronoi generators.");
        cut(normal, limit, id);
    }

private:
    Polygon buffer() {
        if (spare.empty()) return {};
        auto result = std::move(spare.back());
        spare.pop_back();
        result.clear();
        return result;
    }

    // Reuse the clipped faces' storage between neighboring intersections.
    // Only vertices are needed for subsequent cuts and volume integration.
    void reset_piece(const Cell& source) {
        while (faces.size() < source.faces.size())
            faces.push_back({buffer(), {{}, -1}});
        faces.resize(source.faces.size());
        for (size_t i = 0; i < faces.size(); ++i)
            faces[i].vertices = source.faces[i].vertices;
    }

    // An original bisector through an inserted cell can lie on either side
    // of the local origin. Its upper bound can therefore be negative.
    void cut(const Point& normal, double limit, Index id) {
        bool cuts = false;
        for (const auto& face : faces) {
            for (const auto& p : face.vertices)
                if (dot(p, normal) > limit + std::abs(limit) * (16 * eps)) { cuts = true; break; }
            if (cuts) break;
        }
        if (!cuts) return;

        auto cap = buffer();
        cap.reserve(8);
        std::array<double, 16> small;
        std::vector<double> large;
        for (auto& f : faces) {
            auto& face = f.vertices;
            // Both edges incident to a vertex must see the same signed
            // distance. Recomputing the closing vertex outside this loop
            // can change its sign when multiply-add contraction differs.
            double* distances = small.data();
            if (face.size() > small.size()) {
                large.resize(face.size());
                distances = large.data();
            }
            size_t kept = 0;
            for (size_t i = 0; i < face.size(); ++i) {
                distances[i] = limit - dot(face[i], normal);
                kept += distances[i] >= 0;
            }
            if (kept == face.size()) continue;
            if (kept == 0) {
                if (id < 0) spare.push_back(std::move(face));
                face.clear();
                continue;
            }
            scratch.clear();
            Point prev = face.back();
            double a = distances[face.size() - 1];
            for (size_t i = 0; i < face.size(); ++i) {
                const auto& p = face[i];
                const double b = distances[i];
                if ((a >= 0) != (b >= 0)) {
                    const auto q = a >= 0 ? crossing(prev, p, a, b, normal, limit)
                                          : crossing(p, prev, b, a, normal, limit);
                    // Both incident faces meet this edge. Record the cut
                    // vertex only once, independent of face orientation.
                    if (std::find(cap.begin(), cap.end(), q) == cap.end()) cap.push_back(q);
                    // A vertex exactly on the plane is already kept by
                    // the endpoint test below, including on a lattice.
                    if (a != 0 && b != 0) scratch.push_back(q);
                }
                if (b >= 0) scratch.push_back(p);
                prev = p;
                a = b;
            }
            face.swap(scratch);
            if (id < 0 && face.size() < 3) {
                spare.push_back(std::move(face));
                face.clear();
            }
        }
        faces.erase(std::remove_if(faces.begin(), faces.end(), [](const Face& f) {
            return f.vertices.size() < 3;
        }), faces.end());
        if (cap.size() >= 3) {
            order_cap(cap, normal);
            faces.push_back({std::move(cap), {normal, id}});
        }
        if (id < 0) return;  // Intersections no longer need tree pruning.
        radius2 = 0;
        for (const auto& face : faces)
            for (const auto& p : face.vertices) radius2 = std::max(radius2, dot(p, p));
    }

    // The stolen polyhedron need not contain the query. Fan from one of
    // its own vertices so the unsigned tetrahedra still partition it.
    double volume() const {
        if (faces.empty()) return 0;
        const auto& pivot = faces.front().vertices.front();
        double sum = 0;
        for (const auto& face : faces) {
            const auto& f = face.vertices;
            const auto a = f.front() - pivot;
            for (size_t i = 2; i < f.size(); ++i)
                sum += std::abs(determinant(a, f[i - 1] - pivot, f[i] - pivot));
        }
        return sum / 6;
    }

public:
    bool has_wall() const {
        return std::any_of(faces.begin(), faces.end(), [](const Face& face) { return face.owner.id < 0; });
    }

    // In local coordinates u of an original generator d relative to the
    // query, the query takes precisely |u+d|^2 <= |u|^2. Under periodicity,
    // also intersect with the query image's own half-period walls. Otherwise
    // one original site can count the same overlap from more than one image.
    double stolen(const Point& d, const Point& side) {
        cut(d, -0.5 * dot(d, d), -1);
        for (int k = 0; k < 3 && !faces.empty(); ++k) {
            if (side[k] == 0 || d[k] == 0) continue;
            Point normal{};
            normal[k] = d[k] > 0 ? 1.0 : -1.0;
            cut(normal, 0.5 * side[k] - std::abs(d[k]), -1);
        }
        return volume();
    }

    template<class OriginalCell>
    void sibson(const Cell& inserted_cell, std::vector<Share>& row, const Point& side,
                OriginalCell original) const {
        // Only sites incident to a surviving face can lose positive volume:
        // the segment from a stolen point to its previous owner crosses
        // their new bisector inside the old cell. Clip the query cell by
        // those old bisectors, using local coordinates to retain precision.
        const double inserted = inserted_cell.volume();
        double total = 0;
        // Both branches intersect the same pair of convex cells. For a
        // high-degree query, e.g. far from a long line, taking the original
        // cells from the spatial tree avoids testing every pair of faces.
        if (faces.size() > 40) {
            std::vector<Site> images;
            images.reserve(faces.size());
            for (const auto& f : faces)
                if (f.owner.id >= 0) images.push_back(f.owner);
            std::sort(images.begin(), images.end(), [](const Site& a, const Site& b) { return a.id < b.id; });
            for (size_t i = 0; i < images.size();) {
                const auto id = images[i].id;
                Cell old = original(id);
                double value = 0;
                while (i + 1 < images.size() && images[i + 1].id == id)
                    value += Cell(old).stolen(images[i++].pos, side);
                value += old.stolen(images[i++].pos, side);
                total += value;
                if (value > 0) row.push_back({id, value});
            }
        } else {
            Cell piece = inserted_cell;
            for (const auto& a : faces) {
                if (a.owner.id < 0) continue;
                piece.reset_piece(inserted_cell);
                for (const auto& b : faces) {
                    if (b.owner.id < 0 || &b == &a) continue;
                    const Point normal = b.owner.pos - a.owner.pos;
                    double limit = 0;
                    for (int k = 0; k < 3; ++k)
                        limit += normal[k] * (a.owner.pos[k] + b.owner.pos[k]);
                    piece.cut(normal, limit * 0.5, -1);
                    if (piece.faces.empty()) break;
                }
                const double value = piece.volume();
                total += value;
                if (value == 0) continue;
                const auto it = std::lower_bound(row.begin(), row.end(), a.owner.id,
                    [](const Share& share, Index id) { return share.id < id; });
                if (it != row.end() && it->id == a.owner.id) it->weight += value;
                else row.insert(it, {a.owner.id, value});
            }
        }
        if (!(inserted > 0 && total > 0 && std::isfinite(total) && std::isfinite(inserted) &&
              std::abs(total - inserted) <= 1e-9 * inserted))
            throw std::invalid_argument("Unresolved Sibson cell overlap. Recenter or rescale the geometry.");
        for (auto& share : row) share.weight /= total;
    }

    Geometry measure(const Point& site) const {
        // Fan-triangulate each face and use the generator as the fourth
        // vertex of each tetrahedron. All contributions have the same sign.
        double six_volume = 0;
        Point moment{};
        for (const auto& face : faces) {
            const auto& f = face.vertices;
            for (size_t i = 2; i < f.size(); ++i) {
                const double w = std::abs(determinant(f[0], f[i - 1], f[i]));
                six_volume += w;
                for (int k = 0; k < 3; ++k) moment[k] += w * (f[0][k] + f[i - 1][k] + f[i][k]);
            }
        }
        Geometry result{six_volume / 6, {}, 0};
        if (!(result.volume > 0 && std::isfinite(six_volume)))
            throw std::invalid_argument("Unresolved Voronoi cell volume. Rescale the geometry.");
        for (int k = 0; k < 3; ++k) {
            result.center[k] = site[k] + 0.25 * (moment[k] / six_volume);
            if (!std::isfinite(result.center[k])) throw std::invalid_argument("Unresolved Voronoi centroid.");
        }
        const auto center = result.center - site;
        for (const auto& face : faces) {
            for (const auto& p : face.vertices) {
                const auto d = p - center;
                result.radius = std::max(result.radius, dot(d, d));
            }
        }
        result.radius = std::sqrt(result.radius);
        return result;
    }
};

class VoronoiIndex {
    // Copy generator coordinates once, preserving both original IDs and
    // locality from cKDTree.indices. The compact bounds work for *any*
    // permutation and need no knowledge of SciPy's private node layout.
    std::vector<Site> sites;
    std::vector<Index> by_id;
    std::vector<Bounds> bounds;
    Index leaves = 1;
    Point side{};
    bool periodic;
    int line_axis = -1;
    std::vector<std::array<double, 2>> slabs;

    // Two exactly constant coordinates make every old cell a slab. Store
    // its bisectors relative to the generator, in the original source order.
    void prepare_line() {
        int axis = -1;
        for (int k = 0; k < 3; ++k) {
            if (bounds[1].low[k] == bounds[1].high[k]) continue;
            if (axis >= 0) return;
            axis = k;
        }
        if (axis < 0) return;
        auto order = by_id;
        std::sort(order.begin(), order.end(), [&](Index i, Index j) {
            return sites[i].pos[axis] < sites[j].pos[axis];
        });
        slabs.resize(order.size(), {-inf, inf});
        for (size_t j = 0; j < order.size(); ++j) {
            const bool wrap = j + 1 == order.size();
            if (wrap && !periodic) break;
            const Site& a = sites[order[j]];
            const Site& b = sites[order[wrap ? 0 : j + 1]];
            const double dx = (wrap ? side[axis] - a.pos[axis] : -a.pos[axis]) + b.pos[axis];
            if (!(dx > 0)) throw std::invalid_argument("Expected distinct Voronoi generators.");
            slabs[a.id][1] = dx * 0.5;
            slabs[b.id][0] = -dx * 0.5;
        }
        line_axis = axis;
    }

    // Intersect a translated old slab with the query's self-image walls
    // and a single bisector. Off-axis queries still require a 3D volume.
    double slab_overlap(const Bounds& slab, const Point& delta, int mask) const {
        Bounds region = slab;
        Point d = delta;
        double minimum = 0;
        for (int k = 0; k < 3; ++k) {
            if (periodic) {
                if (mask & (1 << k)) {
                    if (d[k] == 0.) return 0.;
                    d[k] += d[k] > 0. ? -side[k] : side[k];
                }
                region.low[k] = std::max(region.low[k], -0.5 * side[k] - d[k]);
                region.high[k] = std::min(region.high[k], 0.5 * side[k] - d[k]);
            }
            if (region.low[k] >= region.high[k]) return 0.;
            minimum += d[k] * (d[k] > 0. ? region.low[k] : region.high[k]);
        }
        if (minimum >= -0.5 * dot(d, d)) return 0.;
        return Cell(region.low, region.high).stolen(d, Point{});
    }

    void line_weights(const Point& p, const Bounds& domain, std::vector<Share>& row) const {
        const int k = line_axis;
        double total = 0.;
        for (Index id = 0; id < static_cast<Index>(sites.size()); ++id) {
            const auto& pos = sites[by_id[id]].pos;
            Bounds slab = periodic ? domain : Bounds{domain.low - pos, domain.high - pos};
            slab.low[k] = std::max(slab.low[k], slabs[id][0]);
            slab.high[k] = std::min(slab.high[k], slabs[id][1]);
            double volume = 0.;
            // At most two images per axis can meet a single query period.
            for (int mask = 0; mask < (periodic ? 8 : 1); ++mask)
                volume += slab_overlap(slab, pos - p, mask);
            if (volume > 0.) row.push_back({id, volume});
            total += volume;
        }
        if (!(total > 0. && std::isfinite(total)))
            throw std::invalid_argument("Unresolved Sibson volume on a line.");
        for (auto& share : row) share.weight /= total;
    }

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

    void clip_tree(Cell& cell, const Point& origin, Index id) const {
        // Prioritize *all* pending siblings by their nearest possible
        // distance. Descending a single subtree first can cut the cell
        // against much of a dense disk before reaching its closest sites.
        struct Visit {
            double d2;
            Index node, first, stop;
            bool operator<(const Visit& b) const { return d2 > b.d2; }
        };
        std::priority_queue<Visit> pending;
        auto enqueue = [&](Index node, Index first, Index stop) {
            const double d2 = bounds[node].lower_bound<false>(origin, side);
            if (d2 <= cell.cutoff2()) pending.push({d2, node, first, stop});
        };
        enqueue(1, 0, static_cast<Index>(sites.size()));
        while (!pending.empty() && pending.top().d2 <= cell.cutoff2()) {
            const auto visit = pending.top();
            pending.pop();
            if (visit.node == 0) {
                cell.clip(sites[visit.first].pos - origin, visit.d2, sites[visit.first].id);
                continue;
            }
            if (visit.d2 > 0 && !cell.overlaps(bounds[visit.node], origin)) continue;
            if (visit.node >= leaves) {
                for (Index i = visit.first; i < visit.stop; ++i) {
                    if (sites[i].id == id) continue;
                    const auto d = sites[i].pos - origin;
                    const double norm2 = dot(d, d);
                    if (norm2 <= cell.cutoff2()) pending.push({norm2, 0, i, i + 1});
                }
            } else {
                const Index mid = visit.first + (visit.stop - visit.first) / 2;
                enqueue(2 * visit.node, visit.first, mid);
                enqueue(2 * visit.node + 1, mid, visit.stop);
            }
        }
    }

    Cell cell_at(const Point& p, Index id, const Bounds& domain) const {
        Cell cell(periodic ? domain.low : domain.low - p, periodic ? domain.high : domain.high - p);
        clip_tree(cell, p, id);
        if (periodic) {
            // Images of the generator itself give the initial +/-L/2
            // walls. Only adjacent replicas can cut that initial box.
            for (int i = -1; i <= 1; ++i)
                for (int j = -1; j <= 1; ++j)
                    for (int k = -1; k <= 1; ++k) {
                        if (!i && !j && !k) continue;
                        const Point q{p[0] + i * side[0], p[1] + j * side[1], p[2] + k * side[2]};
                        clip_tree(cell, q, id);
                    }
        }
        return cell;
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
        by_id.resize(n, -1);
        for (Index i = 0; i < n; ++i) {
            const auto id = ids(i);
            if (id < 0 || id >= n || by_id[id] >= 0) throw std::invalid_argument("Expected a permutation of site IDs");
            by_id[id] = i;
            const Point p{xyz(id, 0), xyz(id, 1), xyz(id, 2)};
            for (int k = 0; k < 3; ++k)
                if (!std::isfinite(p[k]) || (box && (p[k] < 0 || p[k] >= side[k])))
                    throw std::invalid_argument("Expected finite generators inside the fundamental box");
            sites.push_back({p, id});
        }
        while ((n - 1) / leaves >= 16) leaves *= 2;
        bounds.resize(2 * leaves);
        build(1, 0, n);
        prepare_line();
    }

private:
    Bounds domain_for(const std::optional<Array>& limits) const {
        if (periodic == limits.has_value())
            throw py::value_error("Supply cell bounds only for a nonperiodic index.");
        Bounds domain;
        if (limits) {
            if (limits->ndim() != 2 || limits->shape(0) != 2 || limits->shape(1) != 3 || !readable(*limits))
                throw py::value_error("Expected aligned (2, 3) cell bounds.");
            const auto edges = limits->unchecked<2>();
            for (int k = 0; k < 3; ++k) {
                const double a = edges(0, k), b = edges(1, k);
                if (!(std::isfinite(a) && std::isfinite(b) && a < b && a <= bounds[1].low[k] && b >= bounds[1].high[k]))
                    throw py::value_error("Expected finite ordered bounds enclosing every generator.");
                domain.low[k] = a;
                domain.high[k] = b;
            }
        } else {
            for (int k = 0; k < 3; ++k) {
                domain.low[k] = -0.5 * side[k];
                domain.high[k] = 0.5 * side[k];
            }
        }
        return domain;
    }

    void sibson_one(Point p, const Bounds& domain, std::vector<Share>& row) const {
        const Point requested = p;
        for (int k = 0; k < 3; ++k) {
            if (!std::isfinite(p[k])) throw std::invalid_argument("Expected finite Sibson query coordinates.");
            if (periodic) {
                p[k] = std::fmod(p[k], side[k]);
                if (p[k] < 0) p[k] += side[k];
                if (p[k] == side[k]) p[k] = 0;
            } else if (p[k] < domain.low[k] || p[k] > domain.high[k]) {
                throw std::invalid_argument("Sibson query lies outside the finite domain.");
            }
        }
        const auto match = periodic ? nearest<true>(p) : nearest<false>(p);
        // A translated generator can lose its last bit on reduction
        // modulo the period. Verify its image in the original frame.
        Point image = sites[by_id[match.site.id]].pos;
        if (periodic) {
            for (int k = 0; k < 3; ++k)
                image[k] += std::nearbyint((requested[k] - image[k]) / side[k]) * side[k];
        }
        if (match.site.pos == p || image == requested || sites.size() == 1) {
            row.push_back({match.site.id, 1.0});
            return;
        }
        if (line_axis >= 0) {
            line_weights(p, domain, row);
            return;
        }
        const auto cell = cell_at(p, -1, domain);
        const auto original = [&](Index id) { return cell_at(sites[by_id[id]].pos, id, domain); };
        if (periodic && cell.has_wall()) {
            // A translated copy of the query may hide an old owner's
            // bisector. Any winning image in the half-period box must be
            // within one period per axis. Include its bisector in a wider
            // auxiliary cell, still integrating only the original cell.
            const Bounds expanded{Point{} - side, side};
            cell_at(p, -1, expanded).sibson(cell, row, side, original);
        } else {
            cell.sibson(cell, row, side, original);
        }
    }

public:
    py::tuple sibson_weights(const Array& points, const std::optional<Array>& limits) const {
        if (points.ndim() != 2 || points.shape(1) != 3 || !readable(points))
            throw py::value_error("Expected aligned (N, 3) Sibson queries.");
        const auto domain = domain_for(limits);
        const auto xyz = points.unchecked<2>();
        const Index n = points.shape(0);
        std::vector<std::vector<Share>> rows(n);
        std::exception_ptr failure;
        std::atomic<bool> failed{false};
        {
            py::gil_scoped_release release;
            #pragma omp parallel for if(n >= 64) schedule(dynamic, 8)
            for (Index i = 0; i < n; ++i) {
                if (failed.load(std::memory_order_relaxed)) continue;
                try {
                    sibson_one({xyz(i, 0), xyz(i, 1), xyz(i, 2)}, domain, rows[i]);
                } catch (...) {
                    #pragma omp critical(voronoi_sibson_failure)
                    {
                        if (!failure) failure = std::current_exception();
                    }
                    failed.store(true, std::memory_order_relaxed);
                }
            }
            if (failure) std::rethrow_exception(failure);
        }
        Indices offsets(n + 1);
        auto offset = offsets.mutable_unchecked<1>();
        offset(0) = 0;
        for (Index i = 0; i < n; ++i) offset(i + 1) = offset(i) + static_cast<Index>(rows[i].size());
        Indices ids(offset(n));
        Array weights(offset(n));
        auto id = ids.mutable_unchecked<1>();
        auto weight = weights.mutable_unchecked<1>();
        {
            py::gil_scoped_release release;
            Index j = 0;
            for (const auto& row : rows) {
                for (const auto& share : row) {
                    id(j) = share.id;
                    weight(j++) = share.weight;
                }
            }
        }
        return py::make_tuple(offsets, ids, weights);
    }

    py::tuple cell_geometry(const Indices& ids, const std::optional<Array>& limits) const {
        if (ids.ndim() != 1 || !readable(ids)) throw py::value_error("Expected a vector of aligned site IDs.");
        const auto domain = domain_for(limits);
        const Index n = ids.size();
        Array volumes(n), centers({n, Index(3)}), radii(n);
        const auto requested = ids.unchecked<1>();
        auto volume = volumes.mutable_unchecked<1>();
        auto center = centers.mutable_unchecked<2>();
        auto radius = radii.mutable_unchecked<1>();
        std::exception_ptr failure;
        std::atomic<bool> failed{false};
        {
            py::gil_scoped_release release;
            #pragma omp parallel for if(n >= 128) schedule(dynamic, 16)
            for (Index i = 0; i < n; ++i) {
                if (failed.load(std::memory_order_relaxed)) continue;
                try {
                    const auto id = requested(i);
                    if (id < 0 || id >= static_cast<Index>(sites.size()))
                        throw std::invalid_argument("Invalid Voronoi site ID.");
                    const auto& p = sites[by_id[id]].pos;
                    const auto cell = cell_at(p, id, domain).measure(p);
                    volume(i) = cell.volume;
                    for (int k = 0; k < 3; ++k) center(i, k) = cell.center[k];
                    radius(i) = cell.radius;
                } catch (...) {
                    #pragma omp critical(voronoi_geometry_failure)
                    {
                        if (!failure) failure = std::current_exception();
                    }
                    failed.store(true, std::memory_order_relaxed);
                }
            }
            if (failure) std::rethrow_exception(failure);
        }
        return py::make_tuple(volumes, centers, radii);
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
        .def("cell_geometry", &VoronoiIndex::cell_geometry,
             "Return volumes, unwrapped centroids and centroid radii for the requested site IDs.",
             py::arg("ids").noconvert(), py::arg("bounds").noconvert())
        .def("sibson_weights", &VoronoiIndex::sibson_weights,
             "Return CSR offsets, site IDs and normalized Sibson overlap weights.",
             py::arg("points").noconvert(), py::arg("bounds").noconvert())
        .def("trace", &VoronoiIndex::trace, "Trace near-to-far site IDs and lengths, or return None for SciPy replay.",
             py::arg("start").noconvert(), py::arg("end").noconvert());
}

}  // namespace measurements
