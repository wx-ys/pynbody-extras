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

// Keep the two ordinary sums as compact as the separate scalar walks.
// Both directions of a symmetric pair and both fields on a tree leaf
// share a single radius.
struct PotentialAndForce : PairLaw<PairFactors> {
    PotAccumulator potential;
    AccelAccumulator acceleration;
    void add(const Vec3& d, double mass, const PairFactors& radial) {
        potential.add(d,mass,radial.potential);
        acceleration.add(d,mass,radial.acceleration);
    }
    void store(FieldOutput out, size_t i) const {
        store_result(out.phi,i,potential.finish());
        store_result(out.acceleration,i,acceleration.finish());
    }
    PotentialAndForce& finish() { return *this; }
};

// For the positive Green function g, store g, Dg and D²g with D = (1/r) d/dr.
// With x = target - source the physical signs are -g, grad(g), Hessian(g).
struct Radial {
    double g, d1, d2;
};

inline Radial particle_green(Vec3 x, double h, KernelKind law, bool tidal) {
    const auto pair = PairLaw<PairFactors>::factor(x,h,law);
    const double d1 = -pair.acceleration;
    const double g = -pair.potential;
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

// The reference paths opt into Neumaier summation. Keep the residual
// separate: a much larger negative term can follow a tiny positive one.
// Never evaluate inf-inf in the correction for a singular external pair.
struct CompensatedField {
    Field value, residual;

    static void accumulate(double x, double& sum, double& error) {
        const double next = sum + x;
        if (std::isfinite(next))
            error += std::abs(sum) >= std::abs(x) ? (sum-next)+x : (x-next)+sum;
        sum = next;
    }

    void add(Vec3 d, double mass, Radial green, bool tidal) {
        Field term;
        term.add(d,mass,green,tidal);
        accumulate(term.phi,value.phi,residual.phi);
        for (int axis=0; axis<3; ++axis)
            accumulate(term.acc[axis],value.acc[axis],residual.acc[axis]);
        if (tidal)
            for (int i=0; i<6; ++i)
                accumulate(term.tensor[i],value.tensor[i],residual.tensor[i]);
    }

    void store(FieldOutput out, size_t i) {
        value.phi += residual.phi;
        value.acc += residual.acc;
        if (out.tidal)
            for (int j=0; j<6; ++j) value.tensor[j] += residual.tensor[j];
        value.store(out,i);
    }
};

struct Sources {
    Vec3View positions;
    ScalarView masses, lengths;
    KernelKind law;
    double length(size_t i) const { return lengths ? lengths[i] : 0.0; }
    bool is_self(Vec3View points, ParticleTargets targets) const;
};

inline Vec3 minimum_image(Vec3 x, double box) {
    for (int d = 0; d < 3; ++d) x[d] -= box * std::round(x[d] / box);
    return x;
}

void direct_field(Sources sources, Vec3View points, ParticleTargets targets, FieldOutput out,
                  bool compensated = false);

} // namespace gravity
