#pragma once
// Keep the PyOctree and all borrowed target buffers alive for the complete
// walk. The lock is always released before reacquiring the GIL.
#include "gravity/walk.hpp"

static py::tuple walk_field(PyOctree& tree, PyArr points, OptionalArray rows, OptionalArray lengths,
                            size_t threads, bool tidal, double theta, double box, double alpha,
                            double cutoff, bool taper) {
    const auto targets = triples(points,"targets");
    const auto meta = particle_targets(tree.inner.positions,targets,rows,lengths,box);
    const WalkOptions options{{box,alpha,cutoff},taper,theta};
    WalkCounts counts;
    auto fields = evaluate_field(targets.size(),threads,tidal,[&](FieldOutput out) {
        std::shared_lock lock(tree.mutex);
        counts = screened_walk(tree.inner,targets,meta,options,out);
    });
    return py::make_tuple(fields,counts.far,counts.pairs,counts.shifts,counts.evaluated);
}
