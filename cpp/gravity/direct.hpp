#pragma once
#include <algorithm>
#include <cstddef>
#include <vector>
#include <optional>
#include <type_traits>
#include "gravity/common.hpp"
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
    void check_lengths(std::size_t n) const {
        if (stride_ == 0 && n > 0) n = 1;
        for (std::size_t i = 0; i < n; ++i) check_softening((*this)[i]);
    }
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
                            std::optional<Vec3View> targets, std::optional<KernelKind> kernel, double* out,
                            ParticleTargets particles = {});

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

// The shared radial factor is independent of mass and pair orientation.
// A symmetric pair evaluates it once. Leaves and point queries use the
// same function, including inside the spline support.
struct PairFactors {
    double potential, acceleration;
};

template<class Result>
struct PairLaw {
    static double add_square(double sum, double x) {
#if defined(FP_FAST_FMA) || defined(__FMA__) || defined(__ARM_FEATURE_FMA)
        return std::fma(x, x, sum);
#else
        return sum + x * x;
#endif
    }

    static auto factor(const Vec3& d, double h, KernelKind kernel) {
        // Keep the rounding order identical for paired targets, scalar tails
        // and strided inputs, including the softening term in the distance.
        double r2 = add_square(add_square(d.x * d.x, d.y), d.z);
        if (h > 0.0) {
            if (kernel == KernelKind::Plummer) {
                r2 = add_square(r2, h);
            } else if (r2 < h * h) {
                const double r = std::sqrt(r2 + R2_TINY);
                if constexpr (std::is_same_v<Result, Vec3>) return kernel_accel_factor(kernel, r, h);
                else if constexpr (std::is_same_v<Result, double>) return kernel_potential_per_unit_mass(kernel, r, h);
                else return PairFactors{kernel_potential_per_unit_mass(kernel, r, h), kernel_accel_factor(kernel, r, h)};
            }
        } else if (r2 == 0.0) {
            if constexpr (std::is_same_v<Result, Vec3>) return std::numeric_limits<double>::quiet_NaN();
            else if constexpr (std::is_same_v<Result, double>) return -std::numeric_limits<double>::infinity();
            else return PairFactors{-std::numeric_limits<double>::infinity(), std::numeric_limits<double>::quiet_NaN()};
        }
        const double inv = inv_r_from_r2(r2);
        if constexpr (std::is_same_v<Result, Vec3>) return inv * inv * inv;
        else if constexpr (std::is_same_v<Result, double>) return -inv;
        else return PairFactors{-inv, inv*inv*inv};
    }
};

template<class Result>
struct PairAccumulator : PairLaw<Result> {
    using output_type = Result;
    Result value;
    explicit PairAccumulator(Result initial = {}) : value(initial) {}

    void add(const Vec3& d, double mass, double radial) {
        // A coincident tracer has no field, even for a singular kernel.
        if (mass == 0.0) return;
        if constexpr (std::is_same_v<Result, Vec3>) value += d * (mass * radial);
        else value += mass * radial;
    }

    Result finish() const { return value; }
};

using AccelAccumulator = PairAccumulator<Vec3>;
using PotAccumulator = PairAccumulator<double>;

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
