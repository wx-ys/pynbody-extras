#include "gravity/traversal.hpp"

#include <algorithm>
#include <cmath>
#include <type_traits>
#include <variant>

#include "gravity/common.hpp"

namespace gravity {
namespace detail {

// Squared distance to the nearest point of the node cube, a lower bound
// for every source separation, including near an asymmetric node's corners.
static inline double cube_distance2(Vec3 offsets, double half_size) {
    const double x = std::max(0.0, offsets.x - half_size);
    const double y = std::max(0.0, offsets.y - half_size);
    const double z = std::max(0.0, offsets.z - half_size);
    return x * x + y * y + z * z;
}

// Return the squared length for the expansion, or open the node. Force
// and potential must use the same geometric and softening criteria.
static inline std::optional<double> expansion_length2(
    const Node& node, size_t idx, const TargetArgs& target, double distance2, const TraversalCtx& ctx) {
    if (!(node.size2 < ctx.theta2 * distance2)) return std::nullopt;
    // A distant centre of mass can hide a nearby particle (Springel 2005, eq. 19).
    const Vec3 offset{std::abs(target.target->x - node.center.x),
                      std::abs(target.target->y - node.center.y),
                      std::abs(target.target->z - node.center.z)};
    const double margin = 1.2 * node.half_size;
    if (offset.x <= margin && offset.y <= margin && offset.z <= margin) return std::nullopt;

    const double ht = std::max(target.target_h_opt.value_or(0.0), MIN_SOFTENING);
    const double hi = ctx.hmax ? std::max(ht, ctx.hmax[idx]) : ht;
    if (hi <= 0.0) return 0.0;
    const double b = hi * hi;
    if (ctx.kernel == KernelKind::CubicSplineW2) {
        if (cube_distance2(offset, node.half_size) < b) return std::nullopt;
        return 0.0;
    }
    // The Plummer force never becomes exactly Newtonian. Keep the existing
    // near-field cut and use the softened derivatives outside it.
    const double cutoff = multipole_min_separation_factor(ctx.kernel) * hi;
    if (distance2 <= cutoff * cutoff) return std::nullopt;
    const double lo = ctx.hmin ? std::max(ht, ctx.hmin[idx]) : ht;
    if (lo == hi) return b;
    const double a = lo * lo;
    const double s = 0.5 * (a + b);
    // Bound the relative change in every squared denominator before
    // truncating the spatial series. See ADR-075 for the pairwise bound.
    if (0.5 * (b - a) > ctx.spread_tolerance * (cube_distance2(offset, node.half_size) + s))
        return std::nullopt;
    return s;
}

// ---------------------------------------------------------------------------
// Leaf-level direct summation (port of traversal.rs:84-246)
// ---------------------------------------------------------------------------

void leaf_potential_sum(const LeafArgs& leaf, const TargetArgs& targ, double& out) {
    const std::vector<Vec3>& positions = *leaf.positions;
    const std::vector<size_t>& indices = *leaf.indices;
    const double* masses = leaf.masses;
    const double* softenings = leaf.softenings;

    const Vec3& target = *targ.target;
    std::optional<size_t> skip_self = targ.skip_self;
    std::optional<double> target_h_opt = targ.target_h_opt;
    KernelKind kernel = targ.kernel;

    double tx = target.x;
    double ty = target.y;
    double tz = target.z;

    size_t skip = skip_self.value_or(NO_INDEX);

    double target_h = std::max(target_h_opt.value_or(MIN_SOFTENING), MIN_SOFTENING);
    bool use_softening = (softenings != nullptr) || (target_h > 0.0);

    if (!use_softening) {
        if (masses != nullptr) {
            for (size_t pi : indices) {
                if (pi == skip) {
                    continue;
                }
                const Vec3& p = positions[pi];
                double ddx = p.x - tx;
                double ddy = p.y - ty;
                double ddz = p.z - tz;
                double r2 = ddx * ddx + ddy * ddy + ddz * ddz;
                double inv_r = inv_r_from_r2(r2);
                double m = masses[pi];
                out += -m * inv_r;
            }
        } else {
            for (size_t pi : indices) {
                if (pi == skip) {
                    continue;
                }
                const Vec3& p = positions[pi];
                double ddx = p.x - tx;
                double ddy = p.y - ty;
                double ddz = p.z - tz;
                double r2 = ddx * ddx + ddy * ddy + ddz * ddz;
                double inv_r = inv_r_from_r2(r2);
                out += -inv_r;
            }
        }
        return;
    }

    bool kernel_is_spline = (kernel == KernelKind::CubicSplineW2);

    for (size_t pi : indices) {
        if (pi == skip) {
            continue;
        }
        const Vec3& p = positions[pi];
        double ddx = p.x - tx;
        double ddy = p.y - ty;
        double ddz = p.z - tz;
        double r2 = ddx * ddx + ddy * ddy + ddz * ddz;
        double m = (masses != nullptr) ? masses[pi] : 1.0;

        const double h = softenings ? std::max(std::max(softenings[pi], MIN_SOFTENING), target_h) : target_h;

        if (h <= 0.0 || (kernel_is_spline && r2 >= h * h)) {
            out += -m * inv_r_from_r2(r2);
        } else {
            double r = std::sqrt(r2 + R2_TINY);
            out += m * kernel_potential_per_unit_mass(kernel, r, h);
        }
    }
}

void leaf_acceleration_sum(const LeafArgs& leaf, const TargetArgs& targ, Vec3& out) {
    const std::vector<Vec3>& positions = *leaf.positions;
    const std::vector<size_t>& indices = *leaf.indices;
    const double* masses = leaf.masses;
    const double* softenings = leaf.softenings;

    const Vec3& target = *targ.target;
    std::optional<size_t> skip_self = targ.skip_self;
    std::optional<double> target_h_opt = targ.target_h_opt;
    KernelKind kernel = targ.kernel;

    double tx = target.x;
    double ty = target.y;
    double tz = target.z;

    size_t skip = skip_self.value_or(NO_INDEX);

    double target_h = std::max(target_h_opt.value_or(MIN_SOFTENING), MIN_SOFTENING);
    bool use_softening = (softenings != nullptr) || (target_h > 0.0);

    if (!use_softening) {
        if (masses != nullptr) {
            for (size_t pi : indices) {
                if (pi == skip) {
                    continue;
                }
                const Vec3& p = positions[pi];
                double ddx = p.x - tx;
                double ddy = p.y - ty;
                double ddz = p.z - tz;
                double r2 = ddx * ddx + ddy * ddy + ddz * ddz;
                double inv_r, inv_r3;
                inv_r_and_inv_r3_from_r2(r2, inv_r, inv_r3);
                double m = masses[pi];
                out += Vec3(m * ddx * inv_r3, m * ddy * inv_r3, m * ddz * inv_r3);
            }
        } else {
            for (size_t pi : indices) {
                if (pi == skip) {
                    continue;
                }
                const Vec3& p = positions[pi];
                double ddx = p.x - tx;
                double ddy = p.y - ty;
                double ddz = p.z - tz;
                double r2 = ddx * ddx + ddy * ddy + ddz * ddz;
                double inv_r, inv_r3;
                inv_r_and_inv_r3_from_r2(r2, inv_r, inv_r3);
                out += Vec3(ddx * inv_r3, ddy * inv_r3, ddz * inv_r3);
            }
        }
        return;
    }

    bool kernel_is_spline = (kernel == KernelKind::CubicSplineW2);

    for (size_t pi : indices) {
        if (pi == skip) {
            continue;
        }
        const Vec3& p = positions[pi];
        double ddx = p.x - tx;
        double ddy = p.y - ty;
        double ddz = p.z - tz;
        double r2 = ddx * ddx + ddy * ddy + ddz * ddz;
        double m = (masses != nullptr) ? masses[pi] : 1.0;

        const double h = softenings ? std::max(std::max(softenings[pi], MIN_SOFTENING), target_h) : target_h;

        if (h <= 0.0 || (kernel_is_spline && r2 >= h * h)) {
            double inv_r, inv_r3;
            inv_r_and_inv_r3_from_r2(r2, inv_r, inv_r3);
            out += Vec3(m * ddx * inv_r3, m * ddy * inv_r3, m * ddz * inv_r3);
        } else {
            double r = std::sqrt(r2 + R2_TINY);
            double g = kernel_accel_factor(kernel, r, h);
            out += Vec3(m * ddx * g, m * ddy * g, m * ddz * g);
        }
    }
}

// A single walk for potentials and accelerations. Select the payload type
// once per target so no run-time order dispatch is needed at a node.
template<class Result, class Moments>
static Result traverse(const Octree& tree, const TargetArgs& target, const TraversalCtx& ctx, Moments moments) {
    Result out{};
    const Vec3& point = *target.target;
    // Follow the subdivision tie-breaking to exclude just the matched row.
    size_t target_branch = target.skip_self ? 0 : NO_INDEX;
    size_t idx = 0;
    while (idx != NO_INDEX) {
        const NodeBh& source = (*ctx.bh)[idx];
        if (source.mass == 0.0) {
            idx = tree.next_branch[idx];
            continue;
        }
        const Node& node = tree.nodes[idx];
        if (!node.children) {
            LeafArgs leaf{&tree.positions, &node.indices, ctx.masses, ctx.softenings};
            if constexpr (std::is_same_v<Result, Vec3>)
                leaf_acceleration_sum(leaf, target, out);
            else
                leaf_potential_sum(leaf, target, out);
            idx = tree.next_branch[idx];
            continue;
        }
        if (idx == target_branch) {
            target_branch = (*node.children)[node.octant(point)];
            idx = tree.first_subnode[idx];
            continue;
        }
        const Vec3 d = source.com - point;
        const double distance2 = norm2(d);
        const auto eps2 = expansion_length2(node, idx, target, distance2, ctx);
        if (!eps2) {
            idx = tree.first_subnode[idx];
            continue;
        }
        if constexpr (std::is_same_v<Moments, std::nullptr_t>) {
            const double inv = inv_r_from_r2(distance2 + *eps2);
            if constexpr (std::is_same_v<Result, Vec3>)
                out += d * (source.mass * inv * inv * inv);
            else
                out -= source.mass * inv;
        } else {
            using Moment = typename std::remove_pointer_t<Moments>::value_type;
            using Eval = MultipoleEval<Moment::max_order>;
            const auto derivatives = Eval::derivatives(d.x, d.y, d.z, *eps2);
            if constexpr (std::is_same_v<Result, Vec3>)
                out += Eval::acceleration((*moments)[idx], derivatives);
            else
                out += Eval::potential((*moments)[idx], derivatives);
        }
        idx = tree.next_branch[idx];
    }
    return out;
}

} // namespace detail

namespace {

// A missing point view selects self gravity, including self exclusion and the
// target particle's own softening. Accumulate in a thread-local value so that
// neither output format needs initialization or an intermediate result array.
template <typename Result, typename Output>
void evaluate_tree(const Octree& tree, std::optional<Vec3View> points, double theta, Output* out,
                   ParticleTargets particles = {}) {
    const size_t n = points ? points->size() : tree.positions.size();
    const double capped = std::min(theta * theta, 0.25);
    const detail::TraversalCtx ctx{
        &tree.bh_payload(),
        tree.masses ? tree.masses->data() : nullptr,
        tree.softenings ? tree.softenings->data() : nullptr,
        tree.hmin ? tree.hmin->data() : nullptr,
        tree.hmax ? tree.hmax->data() : nullptr,
        theta * theta,
        capped * capped / 32.0,
        tree.kernel,
    };

    const auto evaluate = [&](size_t i) {
        const Vec3 target = points ? (*points)[i] : tree.positions[i];
        std::optional<size_t> skip_self;
        std::optional<double> target_h;
        if (!points) {
            skip_self = i;
            if (ctx.softenings) target_h = ctx.softenings[i];
        } else {
            if (particles.source_indices && particles.source_indices[i] >= 0)
                skip_self = static_cast<size_t>(particles.source_indices[i]);
            if (particles.softenings) target_h = particles.softenings[i];
        }

        const detail::TargetArgs query{&target, skip_self, target_h, ctx.kernel};
        const Result result = tree.multipoles
            ? std::visit([&](const auto& moments) {
                  return detail::traverse<Result>(tree, query, ctx, &moments);
              }, *tree.multipoles)
            : detail::traverse<Result>(tree, query, ctx, nullptr);
        store_result(out, i, result);
    };
    if (n < 1024) {
        for (size_t i = 0; i < n; ++i) evaluate(i);
    } else {
#pragma omp parallel for schedule(static)
        for (std::ptrdiff_t i = 0; i < static_cast<std::ptrdiff_t>(n); ++i) {
            evaluate(static_cast<size_t>(i));
        }
    }
}

} // namespace

void compute_accelerations_into(const Octree& tree, double theta, double* out) {
    evaluate_tree<Vec3>(tree, std::nullopt, theta, out);
}

void compute_potentials_into(const Octree& tree, double theta, double* out) {
    evaluate_tree<double>(tree, std::nullopt, theta, out);
}

void accelerations_at_points_into(const Octree& tree, Vec3View points, double theta, double* out,
                                  ParticleTargets particles) {
    evaluate_tree<Vec3>(tree, points, theta, out, particles);
}

void potentials_at_points_into(const Octree& tree, Vec3View points, double theta, double* out) {
    evaluate_tree<double>(tree, points, theta, out);
}

void Octree::compute_accelerations(double theta, std::vector<Vec3>& out) const {
    evaluate_tree<Vec3>(*this, std::nullopt, theta, out.data());
}

void Octree::compute_potentials(double theta, std::vector<double>& out) const {
    compute_potentials_into(*this, theta, out.data());
}

void Octree::accelerations_at_points(const std::vector<Vec3>& points, double theta,
                                     std::vector<Vec3>& out) const {
    evaluate_tree<Vec3>(*this, Vec3View(points), theta, out.data());
}

void Octree::potentials_at_points(const std::vector<Vec3>& points, double theta,
                                  std::vector<double>& out) const {
    potentials_at_points_into(*this, points, theta, out.data());
}

// ---------------------------------------------------------------------------
// Free-function wrappers
// ---------------------------------------------------------------------------

void compute_accelerations(const Octree& tree, double theta, std::vector<Vec3>& out) {
    tree.compute_accelerations(theta, out);
}

void compute_potentials(const Octree& tree, double theta, std::vector<double>& out) {
    tree.compute_potentials(theta, out);
}

void accelerations_at_points(const Octree& tree, const std::vector<Vec3>& points, double theta,
                             std::vector<Vec3>& out) {
    tree.accelerations_at_points(points, theta, out);
}

void potentials_at_points(const Octree& tree, const std::vector<Vec3>& points, double theta,
                          std::vector<double>& out) {
    tree.potentials_at_points(points, theta, out);
}

} // namespace gravity
