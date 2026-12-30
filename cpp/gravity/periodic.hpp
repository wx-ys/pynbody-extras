#pragma once
// Real-space Ewald complement shared by lattice sums and short-range walks.
#include "gravity/field.hpp"

namespace gravity {

struct Split {
    double box, alpha, cutoff;
    void check() const;
};

// D^n [erfc(alpha*q)/q], q² = r² + eps². Up to n=5 for Cartesian translations.
void screened_derivatives(double q2, double alpha, int order, double* d);

// Subtract the long-range part analytically inside a compact kernel. The
// matched case removes only the physical central pair, leaving its regular part.
Radial short_green(Vec3 x, double h, KernelKind law, double alpha, bool matched, bool tidal);

void ewald_real(Sources sources, Vec3View points, ParticleTargets targets, Split split, FieldOutput out,
                bool compensated = false);

} // namespace gravity
