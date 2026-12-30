#include "gravity/walk.hpp"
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
    std::vector<Image> images;
    for (int i = -n; i <= n; ++i)
        for (int j = -n; j <= n; ++j)
            for (int k = -n; k <= n; ++k)
                images.push_back({{i*options.split.box,j*options.split.box,k*options.split.box},
                                  i == 0 && j == 0 && k == 0});
    return images;
}

WalkCounts point_walk(const Octree& tree, Vec3View points, ParticleTargets targets,
                         WalkOptions opt, FieldOutput out) {
    opt.check();
    const int order = std::clamp<int>(tree.multipole_order,2,5);
    const auto images = image_offsets(opt);
    const auto& bh = tree.bh_payload();
    const bool tidal = out.tidal != nullptr;
    const double* h = tree.softenings ? tree.softenings->data() : nullptr;
    const double* m = tree.masses ? tree.masses->data() : nullptr;
    WalkCounts total;
#ifdef _OPENMP
    const int workers = detail::direct_target_threads(tree.positions.size(),points.size(),omp_get_max_threads());
#pragma omp parallel if(workers > 1) num_threads(workers)
#endif
    {
        WalkCounts counts;
#pragma omp for schedule(dynamic,32)
        for (std::ptrdiff_t i = 0; i < static_cast<std::ptrdiff_t>(points.size()); ++i) {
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
                    const Vec3 d = p - bh[idx].com;
                    const double r = std::sqrt(norm2(d));
                    if (bh[idx].mass == 0 || (opt.periodic() && r-cell.radius > opt.outer())) {
                        idx = next;
                        continue;
                    }
                    if (!cell.children) {
                        for (size_t j : cell.indices) {
                            const Vec3 x = p-tree.positions[j];
                            const double length = h ? std::max(h[j],ht) : ht;
                            counts.pairs += opt.pair(value,x,m ? m[j] : 1.0,length,tree.kernel,
                                                     image.central && j == skip,tidal);
                        }
                        idx = next;
                        continue;
                    }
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
        }
#pragma omp critical(gravity_walk_counts)
        { total.merge(counts); }
    }
    return total;
}

} // namespace gravity
