#pragma once
#include "gravity/walk.hpp"

namespace gravity {

// Immutable sources. With self=true the receivers are the very same particles
// in their original row order. An external tree lives for one batch only.
WalkCounts multipole_walk(const Octree& sources, Vec3View points, ParticleTargets targets,
                          WalkOptions options, FieldOutput out, bool self);

} // namespace gravity
