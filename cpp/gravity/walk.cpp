#include "gravity/walk.hpp"
#include "gravity/traversal.hpp"
#include <cmath>
#include <stdexcept>
#ifdef _OPENMP
#include <omp.h>
#endif

namespace gravity {

void WalkOptions::check() const {
    if (!std::isfinite(theta) || theta < 0 || theta > 1 ||
        !std::isfinite(atol) || atol < 0 || !std::isfinite(rtol) || rtol < 0)
        throw std::invalid_argument("Invalid opening angle or error controls");
    if (bounded && atol == 0.0 && rtol == 0.0)
        throw std::invalid_argument("Bounded acceptance requires a positive force tolerance");
    if (split.alpha != 0 || taper) split.check();
}

std::vector<Image> image_offsets(const WalkOptions& options) {
    const int n = options.extent();
    // If the source tree uses its original positive coordinates, a
    // negative probe can be up to 1.5 periods to the left of a source.
    // For mesh splits (cut <= L/2) the usual 27 images always suffice.
    const int first = options.periodic()
        ? -static_cast<int>(std::ceil(options.outer()/options.split.box+0.5)) : 0;
    std::vector<Image> images;
    for (int i = first; i <= n; ++i)
        for (int j = first; j <= n; ++j)
            for (int k = first; k <= n; ++k)
                images.push_back({{i*options.split.box,j*options.split.box,k*options.split.box},
                                  i == 0 && j == 0 && k == 0});
    return images;
}

void check_self_targets(const Octree& tree, Vec3View points, ParticleTargets targets) {
    const double* h = tree.softenings ? tree.softenings->data() : nullptr;
    const Sources rows{tree.positions,{},h,tree.kernel};
    if (!rows.is_self(points,targets))
        throw std::invalid_argument("Self query requires all sources in order with their own softenings");
}

WalkCounts point_walk(const Octree& tree, Vec3View points, ParticleTargets targets,
                         WalkOptions opt, FieldOutput out, bool self) {
    opt.check();
    if (self) check_self_targets(tree,points,targets);
    const int order = std::clamp<int>(tree.multipole_order,2,5);
    const auto images = image_offsets(opt);
    const auto& bh = tree.bh_payload();
    const bool tidal = out.tidal != nullptr;
    const double* h = tree.softenings ? tree.softenings->data() : nullptr;
    const double* m = tree.masses ? tree.masses->data() : nullptr;
    WalkCounts total;
    int workers = 1;
#ifdef _OPENMP
    workers = detail::direct_target_threads(tree.positions.size(),points.size(),omp_get_max_threads());
#pragma omp parallel if(workers > 1) num_threads(workers)
#endif
    {
        WalkCounts counts;
        const auto evaluate = [&](size_t i) {
            const auto skip = targets.source_indices ? static_cast<size_t>(targets.source_indices[i]) : NO_INDEX;
            const double ht = targets.softenings ? targets.softenings[i] : 0;
            Field value;
            cartesian::Local derivatives{};
            for (const auto& image : images) {
                const Vec3 p = points[i] - image.offset;
                size_t idx = 0;
                while (idx != NO_INDEX) {
                    const auto& cell = tree.nodes[idx];
                    const auto next = tree.next_branch[idx];
                    const Vec3 d = image.central ? p - bh[idx].com
                        : image_displacement(points[i],bh[idx].com,image.offset);
                    const double r2 = norm2(d);
                    const double limit = opt.outer() + cell.radius;
                    if (bh[idx].mass == 0 || (opt.periodic() && r2 > limit*limit)) {
                        idx = next;
                        continue;
                    }
                    if (!cell.children) {
                        for (size_t j : cell.indices) {
                            const Vec3 x = image.central ? p-tree.positions[j]
                                : image_displacement(points[i],tree.positions[j],image.offset);
                            const double length = h ? std::max(h[j],ht) : ht;
                            counts.pairs += opt.pair(value,x,m ? m[j] : 1.0,length,tree.kernel,
                                                     image.central && j == skip,tidal);
                        }
                        idx = next;
                        continue;
                    }
                    const double r = std::sqrt(r2);
                    const double lo = std::max(node_min(tree,idx),ht);
                    const double hi = std::max(node_max(tree,idx),ht);
                    if (cell.opening_size2 < opt.theta*opt.theta*r*r &&
                        opt.expandable(r,cell.radius,tree.kernel,lo,hi)) {
                        cartesian::interact(derivatives,tree,idx,d,tree.kernel == KernelKind::Plummer ? hi*hi : 0.,
                                             opt.split.alpha,order,cartesian::Receiver::TreePoint,tidal);
                        ++counts.far;
                        idx = next;
                    } else {
                        idx = tree.first_subnode[idx];
                    }
                }
            }
            cartesian::add_point(value,derivatives,tidal);
            value.store(out,i);
        };
        detail::tree_targets(tree,points.size(),self,workers,evaluate);
#pragma omp critical(gravity_walk_counts)
        { total.merge(counts); }
    }
    return total;
}

} // namespace gravity
