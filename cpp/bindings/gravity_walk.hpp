#pragma once
// Keep the PyOctree and all borrowed target buffers alive for the complete
// walk. The lock is always released before reacquiring the GIL.
#include "gravity/fmm.hpp"

static py::tuple walk_field(PyOctree& tree, PyArr points, OptionalArray rows, OptionalArray lengths,
                            size_t threads, bool tidal, double theta, double box, double alpha,
                            double cutoff, bool taper, bool dual, bool self, double rtol, double atol,
                            bool bounded, size_t target_capacity) {
    const auto targets = triples(points,"targets");
    const auto meta = particle_targets(tree.inner.positions,targets,rows,lengths,box);
    const WalkOptions options{{box,alpha,cutoff},taper,theta,rtol,atol,bounded};
    WalkCounts counts;
    auto fields = evaluate_field(targets.size(),threads,tidal,[&](FieldOutput out) {
        std::shared_lock lock(tree.mutex);
        counts = dual ? multipole_walk(tree.inner,targets,meta,options,out,self,target_capacity)
                      : point_walk(tree.inner,targets,meta,options,out);
    });
    return py::make_tuple(fields,counts.far,counts.pairs,counts.shifts,counts.evaluated,
                          counts.max_bound,counts.refined);
}
