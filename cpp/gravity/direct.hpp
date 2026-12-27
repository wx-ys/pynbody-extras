#pragma once
#include <algorithm>
#include <cstddef>
#include <vector>
#include <optional>
#include "gravity/vec3.hpp"
#include "gravity/kernel.hpp"

namespace gravity {

// Missing masses mean unit weights. Missing softenings are tested separately.
class ScalarView {
    const double* doubles_ = nullptr;
    const float* singles_ = nullptr;
    std::ptrdiff_t stride_;

public:
    ScalarView(const double* p = nullptr, std::ptrdiff_t stride = 1) : doubles_(p), stride_(stride) {}
    ScalarView(const float* p, std::ptrdiff_t stride) : singles_(p), stride_(stride) {}
    const double* packed_double() const { return stride_ == 1 ? doubles_ : nullptr; }
    const float* packed_float() const { return stride_ == 1 ? singles_ : nullptr; }
    explicit operator bool() const { return doubles_ || singles_; }
    double operator[](std::size_t i) const {
        const auto offset = static_cast<std::ptrdiff_t>(i) * stride_;
        if (doubles_) return doubles_[offset];
        return singles_ ? singles_[offset] : 1.0;
    }
};

// Null targets select self-gravity. The disjoint output holds xyz triples
// or scalar potentials, one per target (no elements for an empty source).
void direct_accelerations_into(Vec3View positions, ScalarView masses, ScalarView softenings,
                               std::optional<Vec3View> targets, std::optional<KernelKind> kernel, double* out,
                               ParticleTargets particles = {});
void direct_potentials_into(Vec3View positions, ScalarView masses, ScalarView softenings,
                            std::optional<Vec3View> targets, std::optional<KernelKind> kernel, double* out);

namespace detail {

// Small target batches can still scan millions of source-target pairs.
// Limit small batches to four workers to reduce overhead on mixed queries.
constexpr int direct_target_threads(std::size_t sources, std::size_t targets, int available) {
    if (targets >= 512) return available;
    if (targets < 32) return 1;
    constexpr std::size_t min_pairs = 1u << 20;
    // Compare with ceil(min_pairs / targets) to avoid overflowing the product.
    const auto min_sources = (min_pairs + targets - 1) / targets;
    return sources >= min_sources ? std::min(available, 4) : 1;
}

} // namespace detail

// ===========================================================================
// Accumulators — allow a single generic loop for both accel & potential
// ===========================================================================

/// Accumulator for gravitational acceleration [ax, ay, az].
struct AccelAccumulator {
    double ax = 0.0, ay = 0.0, az = 0.0;
    using output_type = Vec3;

    // g = m / r^3 -> g = m * invr^3
    void add_newton(double dx, double dy, double dz, double m, double invr) {
        double invr2 = invr * invr;
        double invr3 = invr2 * invr;
        double g = m * invr3;
        ax += dx * g;
        ay += dy * g;
        az += dz * g;
    }

    void add_softened(double dx, double dy, double dz, double m, double r, double h, KernelKind k) {
        double g = m * kernel_accel_factor(k, r, h);
        ax += dx * g;
        ay += dy * g;
        az += dz * g;
    }

    Vec3 finish() const { return Vec3(ax, ay, az); }
};

/// Accumulator for gravitational potential phi.
struct PotAccumulator {
    double phi = 0.0;
    using output_type = double;

    void add_newton(double /*dx*/, double /*dy*/, double /*dz*/, double m, double invr) {
        phi += -m * invr;
    }

    void add_softened(double /*dx*/, double /*dy*/, double /*dz*/, double m, double r, double h, KernelKind k) {
        phi += m * kernel_potential_per_unit_mass(k, r, h);
    }

    double finish() const { return phi; }
};

// ===========================================================================
// Generic direct-sum implementations (defined in direct.cpp)
// ===========================================================================

template <typename A>
std::vector<typename A::output_type> direct_self_impl(
    const std::vector<Vec3>& positions, const double* masses,
    const double* softenings, std::optional<KernelKind> kernel);

template <typename A>
std::vector<typename A::output_type> direct_at_points_impl(
    const std::vector<Vec3>& positions, const double* masses,
    const double* softenings, const std::vector<Vec3>& targets,
    std::optional<KernelKind> kernel);

// ===========================================================================
// Public API — thin wrappers over the generic implementations
// ===========================================================================

// Direct-sum O(N^2) gravitational accelerations (Newtonian, no softening).
std::vector<Vec3> direct_accelerations(const std::vector<Vec3>& positions, const double* masses);

// Direct-sum O(N^2) gravitational accelerations at arbitrary target points.
std::vector<Vec3> direct_accelerations_at_points(
    const std::vector<Vec3>& positions, const double* masses, const std::vector<Vec3>& targets);

// Direct-sum O(N^2) gravitational potentials (Newtonian, no softening).
std::vector<double> direct_potentials(const std::vector<Vec3>& positions, const double* masses);

// Direct-sum O(N^2) gravitational potentials at arbitrary target points.
std::vector<double> direct_potentials_at_points(
    const std::vector<Vec3>& positions, const double* masses, const std::vector<Vec3>& targets);

// Direct-sum O(N^2) gravitational potentials with softening kernel.
std::vector<double> direct_potentials_kernel(
    const std::vector<Vec3>& positions, const double* masses,
    const double* softenings, KernelKind kernel);

// Direct-sum O(N^2) gravitational accelerations with softening kernel.
std::vector<Vec3> direct_accelerations_kernel(
    const std::vector<Vec3>& positions, const double* masses,
    const double* softenings, KernelKind kernel);

// Direct-sum softened gravitational potentials at arbitrary target points.
std::vector<double> direct_potentials_kernel_at_points(
    const std::vector<Vec3>& positions, const double* masses,
    const double* softenings, const std::vector<Vec3>& targets, KernelKind kernel);

// Direct-sum softened gravitational accelerations at arbitrary target points.
std::vector<Vec3> direct_accelerations_kernel_at_points(
    const std::vector<Vec3>& positions, const double* masses,
    const double* softenings, const std::vector<Vec3>& targets, KernelKind kernel);

} // namespace gravity
