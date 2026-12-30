#include "gravity/field.hpp"

namespace gravity {

// Only the complete particle set with its own pair lengths is eligible
// for a symmetric direct sum. Matched rows can have different floors.
bool Sources::is_self(Vec3View points, ParticleTargets targets) const {
    if (!targets.source_indices || targets.box_size || points.size() != positions.size()) return false;
    for (size_t i = 0; i < points.size(); ++i) {
        if (targets.source_indices[i] != static_cast<std::int64_t>(i)) return false;
        if ((targets.softenings ? targets.softenings[i] : 0.0) != length(i)) return false;
        const auto p = points[i], x = positions[i];
        if (p.x != x.x || p.y != x.y || p.z != x.z) return false;
    }
    return true;
}

} // namespace gravity
