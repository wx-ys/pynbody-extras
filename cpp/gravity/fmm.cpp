#include "gravity/fmm.hpp"
#include "gravity/traversal.hpp"
#include <algorithm>
#include <limits>
#include <memory>
#include <stdexcept>
#include <utility>
#ifdef _OPENMP
#include <omp.h>
#endif

namespace gravity {
namespace {

using cartesian::Local;
using cartesian::Receiver;

// Reduce a lower estimate per particle to all of its ancestors. In the
// corrective sweep the previous absolute error bounds certify the floor.
std::vector<double> force_scales(const Octree& sink, const double* acc,
                                 const std::vector<double>* errors = nullptr) {
    const Vec3View values(acc,sink.positions.size());
    std::vector<double> scales(sink.nodes.size());
    for (size_t a = sink.nodes.size(); a-- > 0;) {
        const Node& cell = sink.nodes[a];
        double g = std::numeric_limits<double>::infinity();
        if (cell.children) {
            for (size_t c : *cell.children)
                if (c != NO_INDEX) g = std::min(g,scales[c]);
        } else {
            for (size_t i : cell.indices) {
                const double norm = std::sqrt(norm2(values[i]));
                g = std::isfinite(norm) ? std::min(g,norm) : 0.0;
            }
            if (errors) g = std::max(0.0,g-(*errors)[a]);
        }
        scales[a] = g;
    }
    return scales;
}

std::vector<double> preliminary(const Octree& source, const Octree& sink,
                                ParticleTargets meta, bool self, double rtol) {
    if (rtol == 0) return {};
    std::vector<double> acc(3*sink.positions.size());
    if (self) compute_accelerations_into(source,0.85,acc.data());
    else accelerations_at_points_into(source,sink.positions,0.85,acc.data(),meta);
    return force_scales(sink,acc.data());
}

struct Candidate {
    size_t node, image;
};
using Neighbours = std::vector<Candidate>;

struct Job {
    size_t node;
    Local local;
    std::shared_ptr<const Neighbours> neighbours;
};

// Directional evaluation gives each receiver exclusive output ownership.
// For unblocked self queries the split and MAC are symmetric under
// (a,b,shift) -> (b,a,-shift). Reversing a pair repeats the contraction
// with the same total Taylor degree instead of racing on another target.
class DualTree {
    const Octree& source;
    const Octree& sink;
    const ParticleTargets meta;
    const WalkOptions opt;
    const FieldOutput output;
    const bool self;
    const bool tidal;
    const int order;
    const std::vector<Image> images;
    std::vector<double> scale;
    // Each receiver is owned by one task. Children inherit the sum of
    // their ancestors' truncation bounds, just like the local expansion.
    mutable std::vector<double> errors;
    const size_t batch;

    bool accurate(size_t a, size_t b, double radius, double r) const {
        if (opt.rtol == 0.0 && opt.atol == 0.0) return true;
        const double q = radius/r;
        const double gap = r-radius;
        // Dehnen (2014), eq. 10 for a total-degree-p expansion. A uniform
        // Plummer length lifts the centre distance to sqrt(r^2+h^2) and
        // leaves the offset unchanged, so r gives a conservative bound.
        double factor = (opt.bounded ? 1+order : 1+order*(1-q))/(gap*gap);
        for (int k = 0; k < order; ++k) factor *= q;
        const auto accepts = [&](size_t target, size_t src) {
            const double threshold = opt.atol + (scale.empty() ? 0.0 : opt.rtol*scale[target]);
            // Allocate each accepted source cell its fraction of total
            // mass. Cells seen by any particle have disjoint memberships.
            const double mass = (*source.bh)[opt.bounded ? 0 : src].mass;
            return mass * factor <= threshold;
        };
        if (!accepts(a,b) || (self && !accepts(b,a))) return false;
        if (opt.bounded) errors[a] += (*source.bh)[b].mass * factor;
        return true;
    }

    void refine(size_t a, Candidate item, Local& local, Neighbours& near, WalkCounts& counts) const {
        const size_t b = item.node;
        const auto& monopole = (*source.bh)[b];
        if (monopole.mass == 0.0) return;
        const auto& target = sink.nodes[a];
        const auto& origin = source.nodes[b];
        const auto& image = images[item.image];
        const auto centre = expansion_centre(sink,a);
        const auto d = image.central ? centre-monopole.com : image_displacement(centre,monopole.com,image.offset);
        const double r = std::sqrt(norm2(d));
        const double radius = target.radius + origin.radius;
        if (opt.periodic() && r-radius > opt.outer()) return;
        const bool leaves = !target.children && !origin.children;
        // Direct evaluation beats a translation for a few particle pairs.
        if (leaves && target.population*origin.population <= 16) {
            near.push_back(item);
            return;
        }
        const double lo = std::max(node_min(sink,a),node_min(source,b));
        const double hi = std::max(node_max(sink,a),node_max(source,b));
        if (opt.expandable(r,radius,source.kernel,lo,hi) && accurate(a,b,radius,r)) {
            const double h2 = source.kernel == KernelKind::Plummer ? hi*hi : 0.0;
            // The external tree uses unit weights. A single point's
            // centre is exactly its position, with no child translations.
            const bool centred = !self && target.population == 1 && !target.children;
            cartesian::interact(local,source,b,d,h2,opt.split.alpha,order,
                                centred ? Receiver::Centre : Receiver::Cell,tidal);
            ++counts.far;
            return;
        }
        if (self && a == b && !leaves) {
            // The same cell on both sides must be split simultaneously,
            // including its noncentral copies.
            for (size_t c : *origin.children)
                if (c != NO_INDEX) near.push_back({c,item.image});
        } else if (origin.children && (!target.children || origin.radius > target.radius ||
                                       (origin.radius == target.radius && b < a))) {
            for (size_t c : *origin.children)
                if (c != NO_INDEX) refine(a,{c,item.image},local,near,counts);
        } else {
            near.push_back(item);
        }
    }

    void finish(size_t a, const Local& local, const Neighbours& neighbours, WalkCounts& counts) const {
        const Vec3 centre = expansion_centre(sink,a);
        for (size_t i : sink.nodes[a].indices) {
            const Vec3 p = sink.positions[i];
            Field value;
            cartesian::evaluate(value,local,p-centre,order,tidal);
            ++counts.evaluated;
            const auto skip = meta.source_indices ? static_cast<size_t>(meta.source_indices[i]) : NO_INDEX;
            const double ht = meta.softenings ? meta.softenings[i] : 0;
            for (auto item : neighbours) {
                const auto& image = images[item.image];
                for (size_t j : source.nodes[item.node].indices) {
                    const Vec3 d = image.central ? p-source.positions[j]
                        : image_displacement(p,source.positions[j],image.offset);
                    const double h = source.softenings ? std::max(ht,(*source.softenings)[j]) : ht;
                    const double mass = source.masses ? (*source.masses)[j] : 1.0;
                    counts.pairs += opt.pair(value,d,mass,h,source.kernel,image.central && j == skip,tidal);
                }
            }
            value.store(output,i);
        }
    }

    // Stream the local expansion down one receiver subtree. Sibling jobs
    // share the remaining source list. No global cell interaction matrix.
    void visit(size_t a, Local local, const Neighbours& candidates, WalkCounts& counts,
               std::vector<Job>* jobs) const {
        Neighbours near;
        near.reserve(candidates.size());
        for (auto item : candidates) refine(a,item,local,near,counts);
        const auto& node = sink.nodes[a];
        if (!node.children) return finish(a,local,near,counts);
        std::shared_ptr<const Neighbours> shared;
        if (jobs) shared = std::make_shared<Neighbours>(std::move(near));
        const Vec3 centre = expansion_centre(sink,a);
        for (size_t c : *node.children) {
            if (c == NO_INDEX) continue;
            Local child{};
            cartesian::descend(child,local,expansion_centre(sink,c)-centre,order);
            ++counts.shifts;
            if (opt.bounded) errors[c] = errors[a];
            if (jobs && sink.nodes[c].population <= batch)
                jobs->push_back({c,child,shared});
            else
                visit(c,child,jobs ? *shared : near,counts,jobs);
        }
    }

public:
    DualTree(const Octree& sources, const Octree& receivers, ParticleTargets targets,
             WalkOptions options, FieldOutput out)
        : source(sources), sink(receivers), meta(targets), opt(options), output(out),
          self(&sources == &receivers), tidal(out.tidal != nullptr),
          order(sources.multipole_order), images(image_offsets(opt)),
          scale(preliminary(source,sink,meta,self,opt.rtol)),
          errors(opt.bounded ? sink.nodes.size() : 0),
          batch(std::max(sink.leaf_capacity,std::min<size_t>(512,sink.positions.size()/32))) {}

    WalkCounts run() {
        WalkCounts result = sweep();
        if (!opt.bounded) return result;
        if (opt.rtol > 0) {
            auto lower = force_scales(sink,output.acceleration,&errors);
            // Verify each leaf against a lower bound on the true force.
            // If the preliminary estimate was optimistic, rerun both
            // directions with the certified floors, preserving symmetry.
            for (size_t a = 0; a < sink.nodes.size(); ++a) {
                if (sink.nodes[a].children || errors[a] <= opt.atol + opt.rtol*lower[a]) continue;
                scale = std::move(lower);
                std::fill(errors.begin(),errors.end(),0.0);
                result.merge(sweep());
                result.refined = true;
                break;
            }
        }
        result.max_bound = *std::max_element(errors.begin(),errors.end());
        return result;
    }

private:
    WalkCounts sweep() const {
        Neighbours roots;
        roots.reserve(images.size());
        for (size_t k = 0; k < images.size(); ++k) roots.push_back({0,k});
        WalkCounts counts;
        std::vector<Job> jobs;
        int workers = 1;
#ifdef _OPENMP
        workers = detail::direct_target_threads(source.positions.size(),sink.positions.size(),omp_get_max_threads());
#endif
        visit(0,{},roots,counts,workers > 1 ? &jobs : nullptr);
        if (jobs.empty()) return counts;
#pragma omp parallel num_threads(workers)
        {
            WalkCounts partial;
#pragma omp for schedule(dynamic,1)
            for (std::ptrdiff_t i = 0; i < static_cast<std::ptrdiff_t>(jobs.size()); ++i) {
                const auto& job = jobs[i];
                visit(job.node,job.local,*job.neighbours,partial,nullptr);
            }
#pragma omp critical(gravity_dual_counts)
            { counts.merge(partial); }
        }
        return counts;
    }
};

} // namespace

WalkCounts multipole_walk(const Octree& sources, Vec3View points, ParticleTargets targets,
                          WalkOptions options, FieldOutput out, bool self, size_t target_capacity) {
    options.check();
    if (sources.multipole_order < 2 || sources.multipole_order > 5 || !sources.multipoles)
        throw std::invalid_argument("FMM requires source moments of order 2 to 5");
    if (options.periodic() && (options.rtol > 0 || options.atol > 0 || options.bounded))
        throw std::invalid_argument("The force error indicator is defined for isolated interactions");
    if (self) {
        check_self_targets(sources,points,targets);
        return DualTree(sources,sources,targets,options,out).run();
    }
    std::vector<Vec3> positions;
    positions.reserve(points.size());
    for (size_t i = 0; i < points.size(); ++i) positions.push_back(points[i]);
    std::optional<std::vector<double>> lengths;
    if (targets.softenings) lengths.emplace(targets.softenings,targets.softenings+points.size());
    // Reuse subdivision, bounding spheres and length extrema. The receiver
    // tree needs no multipoles and does not change the fixed source tree.
    if (target_capacity == 0) target_capacity = sources.leaf_capacity;
    auto sink = Octree::from_owned(std::move(positions),std::nullopt,std::move(lengths),
                                   target_capacity,0,sources.kernel);
    sink.build_mass_payload();
    return DualTree(sources,sink,targets,options,out).run();
}

} // namespace gravity
