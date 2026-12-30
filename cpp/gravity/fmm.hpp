#pragma once
#include "gravity/walk.hpp"

namespace gravity {

// Immutable sources. With self=true the receivers are the very same particles
// in their original row order. Only external batches build a receiver tree.
// A zero target capacity inherits the capacity of the cached sources.
WalkCounts multipole_walk(const Octree& sources, Vec3View points, ParticleTargets targets,
                          WalkOptions options, FieldOutput out, bool self, size_t target_capacity = 0);

} // namespace gravity
