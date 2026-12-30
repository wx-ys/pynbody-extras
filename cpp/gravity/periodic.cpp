#include "gravity/periodic.hpp"
#include <cmath>
#include <stdexcept>

namespace gravity {
namespace {

constexpr double two_over_sqrt_pi = 1.12837916709551257390;

// D^n [erf(alpha*q)/q] is an integral of t^(2n) exp(-alpha² q² t²)
// over [0,1], times 2 alpha (-2 alpha²)^n / sqrt(pi). Use its series
// at small arguments to avoid subtracting divergent powers of 1/r.
Radial long_green(double q2, double alpha, bool tidal) {
    const double z = alpha*alpha*q2;
    const double c = two_over_sqrt_pi*alpha;
    const double a = -2*alpha*alpha;
    if (z < 0.5) {
        double s0 = 1, s1 = 1.0/3, s2 = 1.0/5;
        double w = 1;
        for (int i = 1; i <= 16; ++i) {
            w *= -z/i;
            s0 += w/(2*i+1);
            s1 += w/(2*i+3);
            s2 += w/(2*i+5);
            if (std::abs(w) < 1.e-17) break;
        }
        return {c*s0, c*a*s1, c*a*a*s2};
    }
    const double q = std::sqrt(q2);
    const double g = std::erf(alpha*q)/q;
    const double b = c*std::exp(-z);
    const double d1 = (b-g)/q2;
    return {g, d1, tidal ? (a*b-3*d1)/q2 : 0.0};
}

} // namespace

void Split::check() const {
    if (!(box > 0 && alpha > 0 && cutoff > 0) || !std::isfinite(box) ||
        !std::isfinite(alpha) || !std::isfinite(cutoff) || cutoff/box > 32)
        throw std::invalid_argument("Invalid periodic box, inverse split length or real-space cutoff");
}

void screened_derivatives(double q2, double alpha, int order, double* d) {
    const double q = std::sqrt(q2);
    const double a = -2*alpha*alpha;
    double b = two_over_sqrt_pi*alpha*std::exp(-alpha*alpha*q2);
    d[0] = std::erfc(alpha*q)/q;
    for (int i = 1; i <= order; ++i) {
        d[i] = -((2*i-1)*d[i-1] + b)/q2;
        b *= a;
    }
}

Radial short_green(Vec3 x, double h, KernelKind law, double alpha, bool matched, bool tidal) {
    const double r2 = norm2(x);
    const bool compact = law == KernelKind::CubicSplineW2;
    const double q2 = compact ? r2 : r2+h*h;
    if (matched || (compact && r2 < h*h)) {
        const auto l = long_green(q2, alpha, tidal);
        const auto s = matched ? Radial{} : particle_green(x, h, law, tidal);
        return {s.g-l.g, s.d1-l.d1, s.d2-l.d2};
    }
    if (q2 == 0.0) return particle_green(x, h, law, tidal);
    double d[3]{};
    screened_derivatives(q2, alpha, tidal ? 2 : 1, d);
    return {d[0], d[1], d[2]};
}

template<class Accumulator>
static void accumulate_images(Sources sources, Vec3View points, ParticleTargets targets, Split split, FieldOutput out) {
    split.check();
    const double box = split.box, cut2 = split.cutoff*split.cutoff;
    const int extent = static_cast<int>(std::floor(split.cutoff/box + 0.5));
    const bool tidal = out.tidal != nullptr;
    // Direct reference. Enumerate a sphere of lattice images about each pair,
    // independently of the mesh, linked cells, multipole acceptance or ordering.
#pragma omp parallel for if(points.size() >= 32) schedule(static)
    for (std::ptrdiff_t i = 0; i < static_cast<std::ptrdiff_t>(points.size()); ++i) {
        const auto skip = targets.source_indices ? static_cast<size_t>(targets.source_indices[i]) : NO_INDEX;
        const double ht = targets.softenings ? targets.softenings[i] : 0;
        const Vec3 p = points[i];
        Accumulator value;
        for (size_t j = 0; j < sources.positions.size(); ++j) {
            const double mass = sources.masses[j];
            if (mass == 0) continue;
            const Vec3 dx = minimum_image(p - sources.positions[j], box);
            const double h = std::max(ht, sources.length(j));
            for (int a = -extent; a <= extent; ++a) {
                const double x = dx.x + a*box;
                if (x*x > cut2) continue;
                for (int b = -extent; b <= extent; ++b) {
                    const double y = dx.y + b*box;
                    if (x*x + y*y > cut2) continue;
                    for (int c = -extent; c <= extent; ++c) {
                        const Vec3 r{x, y, dx.z + c*box};
                        if (norm2(r) > cut2) continue;
                        const bool matched = j == skip && a == 0 && b == 0 && c == 0;
                        value.add(r, mass, short_green(r, h, sources.law, split.alpha, matched, tidal), tidal);
                    }
                }
            }
        }
        value.store(out, i);
    }
}

void ewald_real(Sources sources, Vec3View points, ParticleTargets targets, Split split, FieldOutput out,
                bool compensated) {
    if (compensated) accumulate_images<CompensatedField>(sources,points,targets,split,out);
    else accumulate_images<Field>(sources,points,targets,split,out);
}

} // namespace gravity
