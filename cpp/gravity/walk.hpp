#pragma once
#include <algorithm>
#include "gravity/multipole/local.hpp"
#include "gravity/short_range.hpp"

namespace gravity {

struct WalkCounts {
    size_t far = 0, pairs = 0, shifts = 0, evaluated = 0;
    double max_bound = 0;
    bool refined = false;
    void merge(const WalkCounts& c) {
        far += c.far;
        pairs += c.pairs;
        shifts += c.shifts;
        evaluated += c.evaluated;
    }
};

struct WalkOptions {
    // alpha = 0 selects the isolated kernel. For periodic sums all points
    // are reduced before walking. A source chart can contain [0,L)
    // and a probe can extend to -L/2 to avoid a lossy translation.
    Split split{};
    bool taper = false;
    double theta = 0.7;
    double rtol = 0, atol = 0;
    bool bounded = false;
    void check() const;
    bool periodic() const { return split.alpha > 0; }
    double outer() const { return split.cutoff; }
    double inner() const { return taper ? ShortRange{split}.inner() : outer(); }
    int extent() const { return periodic() ? static_cast<int>(std::ceil(outer()/split.box)) : 0; }

    // No multipole across kernel branches, a softening kink or the taper.
    bool expandable(double distance, double radius, KernelKind law, double lo, double hi) const {
        if (radius >= theta*distance || theta == 0.0) return false;
        if (periodic() && (distance+radius > inner() || split.alpha*radius > theta)) return false;
        return law == KernelKind::CubicSplineW2 ? distance-radius >= hi : lo == hi;
    }

    bool pair(Field& value, Vec3 x, double mass, double h, KernelKind law, bool matched, bool tidal) const {
        if (mass == 0.0) return false;
        if (!periodic()) {
            if (matched) return false;
            value.add(x,mass,particle_green(x,h,law,tidal),tidal);
        } else {
            if (norm2(x) > outer()*outer()) return false;
            const auto g = taper ? ShortRange{split}.pair(x,h,law,matched,tidal)
                                 : short_green(x,h,law,split.alpha,matched,tidal);
            value.add(x,mass,g,tidal);
        }
        return true;
    }
};

inline double node_min(const Octree& t, size_t i) { return t.hmin ? (*t.hmin)[i] : 0.0; }
inline double node_max(const Octree& t, size_t i) { return t.hmax ? (*t.hmax)[i] : 0.0; }
inline Vec3 expansion_centre(const Octree& t, size_t i) {
    const auto& bh = (*t.bh)[i];
    return bh.mass == 0 ? t.nodes[i].center : bh.com;
}

struct Image {
    Vec3 offset;
    bool central;
};

std::vector<Image> image_offsets(const WalkOptions& options);
void check_self_targets(const Octree& tree, Vec3View points, ParticleTargets targets);
WalkCounts point_walk(const Octree& tree, Vec3View points, ParticleTargets targets,
                         WalkOptions options, FieldOutput out, bool self);

} // namespace gravity
