#pragma once

#include <cstddef>
#include <optional>
#include <vector>

#include "gravity/vec3.hpp"
#include "gravity/octree.hpp"
#include "gravity/kernel.hpp"
#include "gravity/multipole/eval.hpp"

namespace gravity {

// Free-function wrappers over the Octree traversal methods for vector callers.
void compute_accelerations(const Octree& tree, double theta, std::vector<Vec3>& out);
void compute_potentials(const Octree& tree, double theta, std::vector<double>& out);
void accelerations_at_points(const Octree& tree, const std::vector<Vec3>& points, double theta,
                             std::vector<Vec3>& out);
void potentials_at_points(const Octree& tree, const std::vector<Vec3>& points, double theta,
                          std::vector<double>& out);

// Borrow external targets for this call only. The caller supplies a disjoint
// contiguous output with three doubles (x, y, z) per acceleration or one per
// potential, sized for the tree's particles or the external targets.
void compute_accelerations_into(const Octree& tree, double theta, double* out);
void compute_potentials_into(const Octree& tree, double theta, double* out);
void accelerations_at_points_into(const Octree& tree, Vec3View points, double theta, double* out,
                                  ParticleTargets particles = {});
void potentials_at_points_into(const Octree& tree, Vec3View points, double theta, double* out,
                               ParticleTargets particles = {});

// Joint potential and acceleration using the same opening decisions.
void tree_field(const Octree& tree, std::optional<Vec3View> points, double theta,
                double* phi, double* acceleration, ParticleTargets particles = {});

namespace detail {

// Call once per worker inside a parallel region. The evaluation may
// keep private counters. No two iterations write the same output row.
template<class Evaluate>
inline void tree_targets(const Octree& tree, size_t n, bool self, int workers, const Evaluate& evaluate) {
    // Reuse the octree's grouping without permuting inputs or allocating
    // a second index. Every leaf owns disjoint output rows. For a small
    // number of leaves distribute the targets themselves instead.
    if (self && n >= 1024 && tree.nodes.size() >= 32*static_cast<size_t>(workers)) {
#pragma omp for schedule(dynamic,16)
        for (std::ptrdiff_t j = 0; j < static_cast<std::ptrdiff_t>(tree.nodes.size()); ++j) {
            const auto& node = tree.nodes[static_cast<size_t>(j)];
            if (!node.children) for (size_t i : node.indices) evaluate(i);
        }
    } else {
#pragma omp for schedule(dynamic,8)
        for (std::ptrdiff_t i = 0; i < static_cast<std::ptrdiff_t>(n); ++i) evaluate(static_cast<size_t>(i));
    }
}

// Hot-path argument bundles passed through the treewalk.
struct TargetArgs {
    Vec3 point;
    size_t skip;
    double h;
};

struct TraversalCtx {
    const std::vector<NodeBh>* bh;
    const double* masses;      // nullptr when absent
    const double* softenings;  // nullptr when absent
    const double* hmin;        // nullptr when absent
    const double* hmax;        // nullptr when absent
    const SofteningMoment* length_moments;  // mixed Plummer sources only
    double theta2;
    double spread_tolerance;
    double cutoff_factor;
};

} // namespace detail
} // namespace gravity
