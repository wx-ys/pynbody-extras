#include "gravity/field.hpp"
#ifdef _OPENMP
#include <omp.h>
#endif

namespace gravity {

// Joint queries with tides use one distance per source and no pair matrix.
// The specialised single-quantity direct paths retain their packed fast loops.
template<class Accumulator>
static void accumulate_pairs(Sources sources, Vec3View points, ParticleTargets targets, FieldOutput out) {
    const bool tidal = out.tidal != nullptr;
#ifdef _OPENMP
    const int workers = detail::direct_target_threads(sources.positions.size(), points.size(), omp_get_max_threads());
#pragma omp parallel for if(workers > 1) num_threads(workers) schedule(static)
#endif
    for (std::ptrdiff_t i = 0; i < static_cast<std::ptrdiff_t>(points.size()); ++i) {
        const auto skip = targets.source_indices ? static_cast<size_t>(targets.source_indices[i]) : NO_INDEX;
        const double ht = targets.softenings ? targets.softenings[i] : 0.0;
        const Vec3 p = points[i];
        Accumulator value;
        for (size_t j = 0; j < sources.positions.size(); ++j) {
            const double m = sources.masses[j];
            if (j == skip || m == 0.0) continue;
            Vec3 x = p - sources.positions[j];
            if (targets.box_size > 0) x = minimum_image(x, targets.box_size);
            const double h = std::max(ht, sources.length(j));
            value.add(x, m, particle_green(x, h, sources.law, tidal), tidal);
        }
        value.store(out, i);
    }
}

void direct_field(Sources sources, Vec3View points, ParticleTargets targets, FieldOutput out, bool compensated) {
    if (compensated) accumulate_pairs<CompensatedField>(sources,points,targets,out);
    else accumulate_pairs<Field>(sources,points,targets,out);
}

} // namespace gravity
