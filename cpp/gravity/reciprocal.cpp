#include "gravity/reciprocal.hpp"
#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace gravity {
namespace {
constexpr int max_radius = 80;
using Complex = Harmonics::Complex;

// Evaluate exp(i k.x) with three fundamental angles per point. Signed
// harmonics share both one-dimensional powers and the xy product.
struct Phases {
    Complex x[2*max_radius+1], y[2*max_radius+1], z[2*max_radius+1];
    static void fill(Complex* p, double angle, int radius) {
        const Complex w{std::cos(angle),std::sin(angle)};
        p[0] = 1.0;
        for (int j = 1; j <= radius; ++j) {
            p[j] = p[j-1]*w;
            p[-j] = std::conj(p[j]);
        }
    }
    void init(Vec3 angles, int radius) {
        fill(x+max_radius,angles.x,radius);
        fill(y+max_radius,angles.y,radius);
        fill(z+max_radius,angles.z,radius);
    }
};
} // namespace

Harmonics::Harmonics(const std::int32_t* indices, size_t n, double box)
    : frequency(2*std::acos(-1.0)/box), count(n) {
    if (!std::isfinite(frequency) || frequency <= 0 || n > 8192 || n == 0)
        throw std::invalid_argument("Expected a positive finite box and 1 to 8192 modes");
    for (size_t j = 0; j < n; ++j) {
        const int x = indices[3*j], y = indices[3*j+1], z = indices[3*j+2];
        for (int i : {x,y,z}) {
            if (i < -max_radius || i > max_radius)
                throw std::invalid_argument("Reciprocal index outside the supported range");
            radius = std::max(radius,std::abs(i));
        }
        if (!runs.empty() && x == runs.back().x && y == runs.back().y && z == runs.back().stop)
            ++runs.back().stop;
        else
            runs.push_back({x,y,z,z+1});
    }
}

void Harmonics::project(Vec3View points, ScalarView mass, Complex* out) const {
    // Fixed source blocks bound workspace and keep reduction order independent
    // of the number of workers. Each tile has at most 32 partial transforms.
    constexpr size_t block = 256, batch = 32;
    const auto blocks = (points.size()+block-1)/block;
    std::vector<Complex> partial(std::min(batch,blocks)*count);
    std::fill(out,out+count,Complex{});
#pragma omp parallel if(blocks >= 2)
    {
        Phases phases;
        for (size_t base = 0; base < blocks; base += batch) {
            const auto length = static_cast<std::ptrdiff_t>(std::min(batch,blocks-base));
#pragma omp for schedule(static)
            for (std::ptrdiff_t b = 0; b < length; ++b) {
                auto* sums = partial.data()+b*count;
                std::fill(sums,sums+count,Complex{});
                const size_t start = (base+b)*block;
                const size_t end = std::min(points.size(),start+block);
                for (size_t i = start; i < end; ++i) {
                    const double weight = mass[i];
                    if (weight == 0.0) continue;
                    phases.init(points[i]*(-frequency),radius);
                    auto* p = sums;
                    for (const auto& group : runs) {
                        const auto xy = weight*(phases.x[max_radius+group.x]*phases.y[max_radius+group.y]);
                        for (int z = group.start; z < group.stop; ++z)
                            *p++ += xy*phases.z[max_radius+z];
                    }
                }
            }
#pragma omp for schedule(static)
            for (std::ptrdiff_t j = 0; j < static_cast<std::ptrdiff_t>(count); ++j) {
                Complex sum{};
                for (std::ptrdiff_t b = 0; b < length; ++b) sum += partial[b*count+j];
                out[j] += sum;
            }
        }
    }
}

void Harmonics::evaluate(Vec3View points, const Complex* coefficients, FieldOutput out) const {
#pragma omp parallel if(points.size() >= 32)
    {
        Phases phases;
#pragma omp for schedule(static)
        for (std::ptrdiff_t i = 0; i < static_cast<std::ptrdiff_t>(points.size()); ++i) {
            phases.init(points[i]*frequency,radius);
            const auto* p = coefficients;
            Field value;
            for (const auto& group : runs) {
                const auto xy = phases.x[max_radius+group.x]*phases.y[max_radius+group.y];
                const double kx = frequency*group.x;
                const double ky = frequency*group.y;
                for (int z = group.start; z < group.stop; ++z) {
                    const auto mode = (xy*phases.z[max_radius+z])*(*p++);
                    const Vec3 k{kx,ky,frequency*z};
                    value.phi -= mode.real();
                    value.acc -= k*mode.imag();
                    if (out.tidal) value.add_hessian(k,0,-mode.real());
                }
            }
            value.store(out,i);
        }
    }
}

} // namespace gravity
