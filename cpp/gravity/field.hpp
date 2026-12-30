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

// Error-free TwoDiff tail for hi = a - b. For example, 1 - 1e-18
// rounds to 1. Removing a one-box shift before adding the tail keeps
// the finite separation and the direction of the force.
inline double difference_tail(double a, double b, double hi) {
    const double v = a-hi;
    return (a-(hi+v))+(v-b);
}

inline Vec3 image_displacement(Vec3 a, Vec3 b, Vec3 shift) {
    Vec3 d = a-b;
    for (int k = 0; k < 3; ++k)
        if (shift[k] != 0.0)
            d[k] = (d[k]-shift[k]) + difference_tail(a[k],b[k],d[k]);
    return d;
}

inline double closest_delta(double a, double b, double box) {
    const double original = a-b;
    if (std::abs(original) < box/2) return original;
    double d = original;
    double turns = std::round(d/box);
    if (std::abs(turns) >= 0x1p52) {
        // A quotient this large has no fractional bits. Reduce the two
        // endpoints separately, also covering overflow of a-b.
        a = std::remainder(a,box);
        b = std::remainder(b,box);
        d = a-b;
        turns = std::round(d/box);
    }
    const double tail = difference_tail(a,b,d);
    const double main = std::abs(turns) <= 1 ? d-turns*box : std::fma(-turns,box,d);
    const double r = main+tail;
    // Compare the low part too. A displacement just short of half a
    // period can round onto the tie from either direction. Only a true
    // tie follows std::round (image index rounded away from zero).
    if (std::abs(r) == box/2) {
        const double low = difference_tail(main,-tail,r);
        return std::copysign(box/2,low == 0.0 ? -original : -low);
    }
    return std::abs(r) > box/2 ? r-std::copysign(box,r) : r;
}

inline Vec3 minimum_image(Vec3 a, Vec3 b, double box) {
    return {closest_delta(a.x,b.x,box),closest_delta(a.y,b.y,box),closest_delta(a.z,b.z,box)};
}

void direct_field(Sources sources, Vec3View points, ParticleTargets targets, FieldOutput out,
                  bool compensated = false);

} // namespace gravity
