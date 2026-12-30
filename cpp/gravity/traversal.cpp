#include "gravity/traversal.hpp"

#include <algorithm>
#include <cmath>
#include <type_traits>
#include <variant>
#ifdef _OPENMP
#include <omp.h>
#endif

#include "gravity/common.hpp"
#include "gravity/field.hpp"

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

struct Expansion {
    double length2 = 0.0;
    double slope = 0.0;
};

// Force and potential must use the same geometric and softening criteria.
template<bool Softened, KernelKind Law>
static inline std::optional<Expansion> expansion(
    const Node& node, size_t idx, const TargetArgs& target, double distance2, const TraversalCtx& ctx) {
    if (!(node.opening_size2 < ctx.theta2 * distance2)) return std::nullopt;
    // A distant centre of mass can hide a nearby particle (Springel 2005, eq. 19).
    const Vec3 offset{std::abs(target.point.x - node.center.x),
                      std::abs(target.point.y - node.center.y),
                      std::abs(target.point.z - node.center.z)};
    const double margin = 1.2 * node.half_size;
    if (offset.x <= margin && offset.y <= margin && offset.z <= margin) return std::nullopt;

    if constexpr (!Softened) return Expansion{};
    const double ht = target.h;
    const double hi = ctx.hmax ? std::max(ht, ctx.hmax[idx]) : ht;
    if (hi <= 0.0) return Expansion{};
    const double b = hi * hi;
    if constexpr (Law == KernelKind::CubicSplineW2) {
        if (cube_distance2(offset, node.half_size) < b) return std::nullopt;
        return Expansion{};
    }
    // The Plummer force never becomes exactly Newtonian. Keep the existing
    // near-field cut and use the softened derivatives outside it.
    const double cutoff = ctx.cutoff_factor * hi;
    if (distance2 <= cutoff * cutoff) return std::nullopt;
    const double lo = ctx.hmin ? std::max(ht, ctx.hmin[idx]) : ht;
    const double a = lo * lo;
    if (a == b) return Expansion{b};
    const double s = 0.5 * (a + b);
    // Approximate max(z, ht^2) - s by slope * (z - s), z = source h^2.
    // Bound both the Taylor remainder and the error at the kink (ADR-075).
    const double inv = 0.5 / (cube_distance2(offset, node.half_size) + s);
    const double q = (b - a) * inv;
    const double lower = ctx.hmin[idx] * ctx.hmin[idx];
    const double slope = a == lower ? 1.0 : (b - a) / (b - lower);
    const double error = slope * (a - lower) * inv;
    // Also resolve cells with a large mixed length/spatial quadrupole
    // scale. The length bound alone does not constrain spatial truncation.
    const double mixed = q * (node.opening_size2 / distance2);
    if (!(q * q + error + mixed <= ctx.spread_tolerance)) return std::nullopt;
    return Expansion{s, slope};
}

// The same two sums serve single and combined calls. The result type
// selects one scalar, one vector or both at compile time.
template<class Result>
static auto& accumulator(PotentialAndForce& out) {
    if constexpr (std::is_same_v<Result, Vec3>) return out.acceleration;
    else if constexpr (std::is_same_v<Result, double>) return out.potential;
    else return out;
}

template<class Result>
static inline void correct_plummer(PotentialAndForce& out, double weight, Vec3 first,
                                   Vec3 d, double inv, double slope) {
    const double inv2 = inv * inv;
    const double inv3 = inv2 * inv;
    const double projected = dot3(d, first) * inv2;
    if constexpr (!std::is_same_v<Result, double>)
        out.acceleration.value += (d * (weight - 5.0 * projected) + first) * (-1.5 * slope * inv3 * inv2);
    if constexpr (!std::is_same_v<Result, Vec3>)
        out.potential.value += 0.5 * slope * inv3 * (weight - 3.0 * projected);
}

// Sum from the running value to preserve the source order across leaves.
template<bool Softened, KernelKind Law, class Accumulator>
static inline void leaf_sum(const Octree& tree, const Node& node, const TargetArgs& target,
                            const TraversalCtx& ctx, Accumulator& acc) {
    for (size_t j : node.indices) {
        if (j == target.skip) continue;
        const double m = ctx.masses ? ctx.masses[j] : 1.0;
        double h = 0.0;
        if constexpr (Softened) h = ctx.softenings ? std::max(target.h, ctx.softenings[j]) : target.h;
        const Vec3 d = tree.positions[j] - target.point;
        acc.add(d, m, acc.factor(d, h, Law));
    }
}

// A single walk for potentials and accelerations. Select the kernel and
// payload once per target, keeping law and order dispatch out of the walk.
template<class Result, bool Softened, KernelKind Law = KernelKind::Plummer, class Moments>
static Result traverse(const Octree& tree, const TargetArgs& target, const TraversalCtx& ctx, Moments moments) {
    PotentialAndForce out;
    auto& sum = accumulator<Result>(out);
    const Vec3& point = target.point;
    // Follow the subdivision tie-breaking to exclude just the matched row.
    size_t target_branch = target.skip != NO_INDEX ? 0 : NO_INDEX;
    size_t idx = 0;
    while (idx != NO_INDEX) {
        const NodeBh& source = (*ctx.bh)[idx];
        if (source.mass == 0.0) {
            idx = tree.next_branch[idx];
            continue;
        }
        const Node& node = tree.nodes[idx];
        if (!node.children) {
            leaf_sum<Softened, Law>(tree, node, target, ctx, sum);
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
        const auto cell = expansion<Softened, Law>(node, idx, target, distance2, ctx);
        if (!cell) {
            idx = tree.first_subnode[idx];
            continue;
        }
        double inv;
        if constexpr (std::is_same_v<Moments, std::nullptr_t>) {
            inv = inv_r_from_r2(distance2 + cell->length2);
            if constexpr (!std::is_same_v<Result, double>)
                out.acceleration.value += d * (source.mass * inv * inv * inv);
            if constexpr (!std::is_same_v<Result, Vec3>)
                out.potential.value -= source.mass * inv;
        } else {
            using Moment = typename std::remove_pointer_t<Moments>::value_type;
            using Eval = MultipoleEval<Moment::max_order>;
            const auto derivatives = Eval::derivatives(d.x, d.y, d.z, cell->length2);
            inv = derivatives.d000;
            if constexpr (!std::is_same_v<Result, double>)
                out.acceleration.value += Eval::acceleration((*moments)[idx], derivatives);
            if constexpr (!std::is_same_v<Result, Vec3>)
                out.potential.value += Eval::potential((*moments)[idx], derivatives);
        }
        if constexpr (Softened && Law == KernelKind::Plummer) {
            if (cell->slope != 0.0) {
                const auto& weighted = ctx.length_moments[idx];
                const double weight = weighted.weight - source.mass * cell->length2;
                Vec3 first{};
                if constexpr (!std::is_same_v<Moments, std::nullptr_t>) {
                    const auto& m = (*moments)[idx];
                    if constexpr (std::decay_t<decltype(m)>::max_order >= 2) {
                        // Subtract the same reference length from both moments.
                        first = weighted.first - Vec3{m.m100, m.m010, m.m001} * cell->length2;
                    }
                }
                correct_plummer<Result>(out, weight, first, d, inv, cell->slope);
            }
        }
        idx = tree.next_branch[idx];
    }
    return sum.finish();
}

} // namespace detail

namespace {

// A missing point view selects self gravity, including self exclusion and the
// target particle's own softening. Accumulate in a thread-local value so that
// neither output format needs initialization or an intermediate result array.
template <typename Result, typename Output>
void evaluate_tree(const Octree& tree, std::optional<Vec3View> points, double theta, Output* out,
                   ParticleTargets particles = {}) {
    if (!std::isfinite(theta) || theta < 0.0)
        throw std::invalid_argument("theta must be finite and nonnegative");
    const size_t n = points ? points->size() : tree.positions.size();
    const double capped = std::min(theta * theta, 0.25);
    // A common source length can be folded into the target floor once.
    const bool varying = tree.hmax && tree.hmax->front() != tree.hmin->front();
    const double floor = tree.hmin ? tree.hmin->front() : 0.0;
    const detail::TraversalCtx ctx{
        &tree.bh_payload(),
        tree.masses ? tree.masses->data() : nullptr,
        varying ? tree.softenings->data() : nullptr,
        varying ? tree.hmin->data() : nullptr,
        varying ? tree.hmax->data() : nullptr,
        tree.length_moments.data(),
        std::min(theta * theta, 1.0),
        capped * capped / 64.0,
        multipole_min_separation_factor(tree.kernel),
    };

    const auto evaluate = [&](size_t i) {
        const Vec3 target = points ? (*points)[i] : tree.positions[i];
        size_t skip_self = NO_INDEX;
        double target_h = floor;
        if (!points) {
            skip_self = i;
            if (ctx.softenings) target_h = std::max(floor, ctx.softenings[i]);
        } else {
            if (particles.source_indices && particles.source_indices[i] >= 0)
                skip_self = static_cast<size_t>(particles.source_indices[i]);
            if (particles.softenings) target_h = std::max(floor, particles.softenings[i]);
        }

        const detail::TargetArgs query{target, skip_self, target_h};
        const auto walk = [&](auto moments) {
            if (!varying && target_h == 0.0)
                return detail::traverse<Result, false>(tree, query, ctx, moments);
            if (tree.kernel == KernelKind::CubicSplineW2)
                return detail::traverse<Result, true, KernelKind::CubicSplineW2>(tree, query, ctx, moments);
            return detail::traverse<Result, true>(tree, query, ctx, moments);
        };
        const Result result = tree.multipoles
            ? std::visit([&](const auto& moments) { return walk(&moments); }, *tree.multipoles)
            : walk(nullptr);
        if constexpr (std::is_same_v<Result, PotentialAndForce>) result.store(*out, i);
        else store_result(out, i, result);
    };
    int workers = 1;
#ifdef _OPENMP
    workers = detail::direct_target_threads(tree.positions.size(),n,omp_get_max_threads());
#endif
    // Reuse the octree's grouping without permuting inputs or allocating
    // a second index. Every leaf owns disjoint output rows. For a small
    // number of leaves distribute the targets themselves instead.
    if (!points && n >= 1024 && tree.nodes.size() >= 32*static_cast<size_t>(workers)) {
#pragma omp parallel for if(workers > 1) num_threads(workers) schedule(dynamic,16)
        for (std::ptrdiff_t j = 0; j < static_cast<std::ptrdiff_t>(tree.nodes.size()); ++j) {
            const auto& node = tree.nodes[static_cast<size_t>(j)];
            if (!node.children) for (size_t i : node.indices) evaluate(i);
        }
    } else {
#pragma omp parallel for if(workers > 1) num_threads(workers) schedule(dynamic,8)
        for (std::ptrdiff_t i = 0; i < static_cast<std::ptrdiff_t>(n); ++i) evaluate(static_cast<size_t>(i));
    }
}

} // namespace

void tree_field(const Octree& tree, std::optional<Vec3View> points, double theta,
                double* phi, double* acceleration, ParticleTargets particles) {
    FieldOutput out{phi, acceleration, nullptr};
    evaluate_tree<PotentialAndForce>(tree, points, theta, &out, particles);
}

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

void potentials_at_points_into(const Octree& tree, Vec3View points, double theta, double* out,
                               ParticleTargets particles) {
    evaluate_tree<double>(tree, points, theta, out, particles);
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
