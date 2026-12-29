#pragma once
// Joint potential, acceleration and optional acceleration gradient at one target.
#include "gravity/direct.hpp"
#include <algorithm>
#include <array>
#include <cmath>

namespace gravity {

struct FieldOutput {
    double* phi;
    double* acceleration;
    double* tidal;
};

// For the positive Green function g, store g, Dg and D²g with D = (1/r) d/dr.
// With x = target - source the physical signs are -g, grad(g), Hessian(g).
struct Radial {
    double g, d1, d2;
};

inline Radial particle_green(Vec3 x, double h, KernelKind law, bool tidal) {
    const double d1 = -AccelAccumulator::factor(x, h, law);
    const double g = -PotAccumulator::factor(x, h, law);
    double d2 = 0;
    if (tidal) {
        if (law == KernelKind::CubicSplineW2 && norm2(x) < h*h) {
            const double u = std::sqrt(norm2(x)) / h;
            const double u2 = u*u;
            const double shape = u < 0.5 ? (384.0/5.0 - 96.0*u)
                : (48.0/u - 384.0/5.0 + 32.0*u - 0.2/(u2*u2*u));
            d2 = shape / (h*h*h*h*h);
        } else {
            d2 = -3.0*d1*g*g;
        }
    }
    return {g, d1, d2};
}

struct Field {
    double phi = 0;
    Vec3 acc;
    // Upper triangle ordered xx, xy, xz, yy, yz, zz.
    std::array<double, 6> tensor{};

    void add_hessian(Vec3 x, double d1, double d2) {
        tensor[0] += d1 + d2*x.x*x.x;
        tensor[1] += d2*x.x*x.y;
        tensor[2] += d2*x.x*x.z;
        tensor[3] += d1 + d2*x.y*x.y;
        tensor[4] += d2*x.y*x.z;
        tensor[5] += d1 + d2*x.z*x.z;
    }

    void add(Vec3 x, double m, Radial green, bool tidal) {
        phi -= m * green.g;
        acc += x * (m * green.d1);
        if (tidal) add_hessian(x, m * green.d1, m * green.d2);
    }

    void store(FieldOutput out, size_t i) const {
        out.phi[i] = phi;
        store_result(out.acceleration, i, acc);
        if (out.tidal) {
            auto p = out.tidal + 9*i;
            p[0] = tensor[0]; p[1] = p[3] = tensor[1]; p[2] = p[6] = tensor[2];
            p[4] = tensor[3]; p[5] = p[7] = tensor[4]; p[8] = tensor[5];
        }
    }
};

struct Sources {
    Vec3View positions;
    ScalarView masses, lengths;
    KernelKind law;
    double length(size_t i) const { return lengths ? lengths[i] : 0.0; }
};

inline Vec3 minimum_image(Vec3 x, double box) {
    for (int d = 0; d < 3; ++d) x[d] -= box * std::round(x[d] / box);
    return x;
}

void direct_field(Sources sources, Vec3View points, ParticleTargets targets, FieldOutput out);

} // namespace gravity
