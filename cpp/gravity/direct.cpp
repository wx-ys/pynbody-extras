#include "gravity/direct.hpp"
#include "gravity/common.hpp"
#include <cmath>
#include <cstddef>
#include <algorithm>
#include <type_traits>
#ifdef _OPENMP
#include <omp.h>
#endif

namespace gravity {

// ===========================================================================
// Generic direct-sum implementations
// ===========================================================================

// Self-gravity: compute quantity on each source particle.
//
// For small N (< 512) uses a symmetric pairwise loop (each pair computed once,
// both particles updated). For larger N uses a parallelised per-particle loop.
template <typename A, typename Positions, typename Masses, typename Output>
static void sum_self(const Positions& positions, Masses masses, ScalarView softenings,
                     std::optional<KernelKind> kernel, Output* out) {
    const std::size_t n = positions.size();
    if (!n) return;

    const bool has_softening = softenings && kernel.has_value();
    const KernelKind kernel_kind = kernel.value_or(KernelKind::Plummer);
    const bool kernel_is_spline = kernel_kind == KernelKind::CubicSplineW2;

    if (n < 512) {
        // Symmetric pairwise loop — each (i,j) pair computed once.
        std::vector<A> accums(n);

        for (std::size_t i = 0; i < n; ++i) {
            const Vec3& pi = positions[i];
            const double mi = masses[i];
            const double hi = softenings ? softenings[i] : 0.0;

            for (std::size_t j = i + 1; j < n; ++j) {
                const Vec3& pj = positions[j];
                const double mj = masses[j];

                const double dx = pj.x - pi.x;
                const double dy = pj.y - pi.y;
                const double dz = pj.z - pi.z;
                const double r2 = dx * dx + dy * dy + dz * dz;

                if (has_softening) {
                    const double hj = softenings ? softenings[j] : 0.0;
                    const double h = std::max(hi, hj);
                    if (h <= 0.0 || (kernel_is_spline && r2 >= h * h)) {
                        const double invr = 1.0 / std::sqrt(r2 + R2_TINY);
                        accums[i].add_newton(dx, dy, dz, mj, invr);
                        accums[j].add_newton(-dx, -dy, -dz, mi, invr);
                    } else {
                        const double r = std::sqrt(r2 + R2_TINY);
                        accums[i].add_softened(dx, dy, dz, mj, r, h, kernel_kind);
                        accums[j].add_softened(-dx, -dy, -dz, mi, r, h, kernel_kind);
                    }
                } else {
                    const double invr = 1.0 / std::sqrt(r2 + R2_TINY);
                    accums[i].add_newton(dx, dy, dz, mj, invr);
                    accums[j].add_newton(-dx, -dy, -dz, mi, invr);
                }
            }
        }

        for (std::size_t i = 0; i < n; ++i) store_result(out, i, accums[i].finish());
    } else {
        // Parallel per-particle — each particle sums over all others.
#pragma omp parallel for if(n >= 512) schedule(static)
        for (std::ptrdiff_t i = 0; i < static_cast<std::ptrdiff_t>(n); ++i) {
            A acc;
            const Vec3& pi = positions[static_cast<std::size_t>(i)];
            const double hi = softenings ? softenings[static_cast<std::size_t>(i)] : 0.0;

            for (std::size_t j = 0; j < n; ++j) {
                if (j == static_cast<std::size_t>(i)) {
                    continue;
                }
                const Vec3& pj = positions[j];
                const double mj = masses[j];

                const double dx = pj.x - pi.x;
                const double dy = pj.y - pi.y;
                const double dz = pj.z - pi.z;
                const double r2 = dx * dx + dy * dy + dz * dz;

                if (has_softening) {
                    const double hj = softenings ? softenings[j] : 0.0;
                    const double h = std::max(hi, hj);
                    if (h <= 0.0 || (kernel_is_spline && r2 >= h * h)) {
                        const double invr = 1.0 / std::sqrt(r2 + R2_TINY);
                        acc.add_newton(dx, dy, dz, mj, invr);
                    } else {
                        const double r = std::sqrt(r2 + R2_TINY);
                        acc.add_softened(dx, dy, dz, mj, r, h, kernel_kind);
                    }
                } else {
                    const double invr = 1.0 / std::sqrt(r2 + R2_TINY);
                    acc.add_newton(dx, dy, dz, mj, invr);
                }
            }

            store_result(out, static_cast<std::size_t>(i), acc.finish());
        }
    }
}

template<class A>
inline void add_newtonian(A& sum, const Vec3& source, const Vec3& target, double mass) {
    const Vec3 d = source - target;
    sum.add_newton(d.x, d.y, d.z, mass, inv_r_from_r2(norm2(d)));
}

// Evaluate gravity from source particles at arbitrary target positions.
template <typename A, typename Positions, typename Masses, typename Output>
static void sum_targets(const Positions& positions, Masses masses, ScalarView softenings,
                        Vec3View targets, std::optional<KernelKind> kernel, Output* out) {
    const std::size_t n_src = positions.size();
    const std::size_t n_tgt = targets.size();
    if (!n_src || !n_tgt) return;

    const bool has_softening = softenings && kernel.has_value();
    const KernelKind kernel_kind = kernel.value_or(KernelKind::Plummer);
    const bool kernel_is_spline = kernel_kind == KernelKind::CubicSplineW2;

#ifdef _OPENMP
    const int threads = detail::direct_target_threads(n_src, n_tgt, omp_get_max_threads());
#endif
    if constexpr (std::is_same_v<Masses, const float*>) {
        // Share each promotion to double across adjacent Newtonian queries.
        // The inputs remain packed singles, and each sum visits sources in order.
        if (!has_softening && n_tgt >= 2) {
#pragma omp parallel for if(threads > 1) num_threads(threads) schedule(static)
            for (std::ptrdiff_t t = 0; t < static_cast<std::ptrdiff_t>(n_tgt / 2); ++t) {
                const auto i = 2 * static_cast<std::size_t>(t);
                const Vec3 first = targets[i], second = targets[i+1];
                A a, b;
                for (std::size_t j = 0; j < n_src; ++j) {
                    const Vec3 source = positions[j];
                    const double mass = masses[j];
                    add_newtonian(a, source, first, mass);
                    add_newtonian(b, source, second, mass);
                }
                store_result(out, i, a.finish());
                store_result(out, i+1, b.finish());
            }
            if (n_tgt % 2) {
                const Vec3 last = targets[n_tgt-1];
                A sum;
                for (std::size_t j = 0; j < n_src; ++j)
                    add_newtonian(sum, positions[j], last, masses[j]);
                store_result(out, n_tgt-1, sum.finish());
            }
            return;
        }
    }
#ifdef _OPENMP
#pragma omp parallel for if(threads > 1) num_threads(threads)
#endif
    for (std::ptrdiff_t t = 0; t < static_cast<std::ptrdiff_t>(n_tgt); ++t) {
        A acc;
        const Vec3& tgt = targets[static_cast<std::size_t>(t)];
        const double tx = tgt.x;
        const double ty = tgt.y;
        const double tz = tgt.z;

        for (std::size_t j = 0; j < n_src; ++j) {
            const Vec3& pj = positions[j];
            const double mj = masses[j];

            const double dx = pj.x - tx;
            const double dy = pj.y - ty;
            const double dz = pj.z - tz;
            const double r2 = dx * dx + dy * dy + dz * dz;

            if (has_softening) {
                const double hj = softenings ? softenings[j] : 0.0;
                const double h = std::max(hj, 0.0);
                if (h <= 0.0 || (kernel_is_spline && r2 >= h * h)) {
                    const double invr = 1.0 / std::sqrt(r2 + R2_TINY);
                    acc.add_newton(dx, dy, dz, mj, invr);
                } else {
                    const double r = std::sqrt(r2 + R2_TINY);
                    acc.add_softened(dx, dy, dz, mj, r, h, kernel_kind);
                }
            } else {
                const double invr = 1.0 / std::sqrt(r2 + R2_TINY);
                acc.add_newton(dx, dy, dz, mj, invr);
            }
        }

        store_result(out, static_cast<std::size_t>(t), acc.finish());
    }
}

// Resolve the common packed layouts once per query. Dispatching on the
// source precision for every pair is costly even for moderate target counts.
template<class T>
struct PackedPositions {
    const T* data;
    std::size_t count;
    std::size_t size() const { return count; }
    Vec3 operator[](std::size_t i) const {
        return {data[3*i], data[3*i+1], data[3*i+2]};
    }
};

template<class A>
static void direct_into(Vec3View positions, ScalarView masses, ScalarView softenings,
                        std::optional<Vec3View> targets, std::optional<KernelKind> kernel, double* out) {
    auto run = [&](auto xyz, auto weights) {
        if (targets) sum_targets<A>(xyz, weights, softenings, *targets, kernel, out);
        else sum_self<A>(xyz, weights, softenings, kernel, out);
    };
    if (positions.packed_double() && masses.packed_double())
        run(PackedPositions<double>{positions.packed_double(), positions.size()}, masses.packed_double());
    else if (positions.packed_float() && masses.packed_float())
        run(PackedPositions<float>{positions.packed_float(), positions.size()}, masses.packed_float());
    else
        run(positions, masses);
}

void direct_accelerations_into(Vec3View positions, ScalarView masses, ScalarView softenings,
                               std::optional<Vec3View> targets, std::optional<KernelKind> kernel, double* out) {
    direct_into<AccelAccumulator>(positions, masses, softenings, targets, kernel, out);
}

void direct_potentials_into(Vec3View positions, ScalarView masses, ScalarView softenings,
                            std::optional<Vec3View> targets, std::optional<KernelKind> kernel, double* out) {
    direct_into<PotAccumulator>(positions, masses, softenings, targets, kernel, out);
}

template <typename A>
std::vector<typename A::output_type> direct_self_impl(
    const std::vector<Vec3>& positions, const double* masses,
    const double* softenings, std::optional<KernelKind> kernel) {
    std::vector<typename A::output_type> out(positions.size());
    sum_self<A>(positions, ScalarView(masses), softenings, kernel, out.data());
    return out;
}

template <typename A>
std::vector<typename A::output_type> direct_at_points_impl(
    const std::vector<Vec3>& positions, const double* masses,
    const double* softenings, const std::vector<Vec3>& targets,
    std::optional<KernelKind> kernel) {
    std::vector<typename A::output_type> out(positions.empty() ? 0 : targets.size());
    sum_targets<A>(positions, ScalarView(masses), softenings, targets, kernel, out.data());
    return out;
}

// ===========================================================================
// Public API — thin wrappers over the generic implementations
// ===========================================================================

std::vector<Vec3> direct_accelerations(const std::vector<Vec3>& positions, const double* masses) {
    return direct_self_impl<AccelAccumulator>(positions, masses, nullptr, std::nullopt);
}

std::vector<Vec3> direct_accelerations_at_points(
    const std::vector<Vec3>& positions, const double* masses, const std::vector<Vec3>& targets) {
    return direct_at_points_impl<AccelAccumulator>(positions, masses, nullptr, targets, std::nullopt);
}

std::vector<double> direct_potentials(const std::vector<Vec3>& positions, const double* masses) {
    return direct_self_impl<PotAccumulator>(positions, masses, nullptr, std::nullopt);
}

std::vector<double> direct_potentials_at_points(
    const std::vector<Vec3>& positions, const double* masses, const std::vector<Vec3>& targets) {
    return direct_at_points_impl<PotAccumulator>(positions, masses, nullptr, targets, std::nullopt);
}

std::vector<double> direct_potentials_kernel(
    const std::vector<Vec3>& positions, const double* masses,
    const double* softenings, KernelKind kernel) {
    return direct_self_impl<PotAccumulator>(positions, masses, softenings, std::optional<KernelKind>(kernel));
}

std::vector<Vec3> direct_accelerations_kernel(
    const std::vector<Vec3>& positions, const double* masses,
    const double* softenings, KernelKind kernel) {
    return direct_self_impl<AccelAccumulator>(positions, masses, softenings, std::optional<KernelKind>(kernel));
}

std::vector<double> direct_potentials_kernel_at_points(
    const std::vector<Vec3>& positions, const double* masses,
    const double* softenings, const std::vector<Vec3>& targets, KernelKind kernel) {
    return direct_at_points_impl<PotAccumulator>(positions, masses, softenings, targets, std::optional<KernelKind>(kernel));
}

std::vector<Vec3> direct_accelerations_kernel_at_points(
    const std::vector<Vec3>& positions, const double* masses,
    const double* softenings, const std::vector<Vec3>& targets, KernelKind kernel) {
    return direct_at_points_impl<AccelAccumulator>(positions, masses, softenings, targets, std::optional<KernelKind>(kernel));
}

// ===========================================================================
// Explicit template instantiations
// ===========================================================================

template std::vector<Vec3> direct_self_impl<AccelAccumulator>(const std::vector<Vec3>&, const double*, const double*, std::optional<KernelKind>);
template std::vector<double> direct_self_impl<PotAccumulator>(const std::vector<Vec3>&, const double*, const double*, std::optional<KernelKind>);
template std::vector<Vec3> direct_at_points_impl<AccelAccumulator>(const std::vector<Vec3>&, const double*, const double*, const std::vector<Vec3>&, std::optional<KernelKind>);
template std::vector<double> direct_at_points_impl<PotAccumulator>(const std::vector<Vec3>&, const double*, const double*, const std::vector<Vec3>&, std::optional<KernelKind>);

} // namespace gravity
