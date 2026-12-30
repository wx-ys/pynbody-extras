#include "gravity/direct.hpp"
#include "gravity/common.hpp"
#include "gravity/field.hpp"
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

template<class A>
inline void add_displacement(A& acc, const Vec3& d, double mass, double h, KernelKind kernel) {
    acc.add(d, mass, A::factor(d, h, kernel));
}

// Self-gravity: compute quantity on each source particle.
//
// Evaluate each pair once for a small system or a serial calculation. Parallel
// sums assign a whole target to each worker to avoid shared writes.
template <typename A, typename Positions, typename Masses, typename Output>
static void sum_self(const Positions& positions, Masses masses, ScalarView softenings,
                     std::optional<KernelKind> kernel, Output* out) {
    const std::size_t n = positions.size();
    if (!n) return;

    const bool has_softening = softenings && kernel.has_value();
    const KernelKind kernel_kind = kernel.value_or(KernelKind::Plummer);
    if (has_softening) softenings.check_lengths(n);

#ifdef _OPENMP
    const bool serial = omp_get_max_threads() == 1;
#else
    constexpr bool serial = true;
#endif
    if (n < 512 || serial) {
        // Symmetric pairwise loop — each (i,j) pair computed once.
        std::vector<A> accums(n);

        for (std::size_t i = 0; i < n; ++i) {
            const Vec3& pi = positions[i];
            const double mi = masses[i];
            const double hi = softenings ? softenings[i] : 0.0;

            for (std::size_t j = i + 1; j < n; ++j) {
                const Vec3& pj = positions[j];
                const double mj = masses[j];

                const Vec3 d = pj - pi;
                const double h = has_softening ? std::max(hi, softenings[j]) : 0.0;
                const auto radial = A::factor(d, h, kernel_kind);
                accums[i].add(d, mj, radial);
                accums[j].add(-d, mi, radial);
            }
        }

        for (std::size_t i = 0; i < n; ++i) store_result(out, i, accums[i].finish());
    } else {
        // Parallel per-particle — each particle sums over all others.
#pragma omp parallel for schedule(static)
        for (std::ptrdiff_t i = 0; i < static_cast<std::ptrdiff_t>(n); ++i) {
            A acc;
            const Vec3& pi = positions[static_cast<std::size_t>(i)];
            const double hi = softenings ? softenings[static_cast<std::size_t>(i)] : 0.0;

            for (std::size_t j = 0; j < n; ++j) {
                if (j == static_cast<std::size_t>(i)) {
                    continue;
                }
                const double h = has_softening ? std::max(hi, softenings[j]) : 0.0;
                add_displacement(acc, positions[j] - pi, masses[j], h, kernel_kind);
            }

            store_result(out, static_cast<std::size_t>(i), acc.finish());
        }
    }
}

template<class A>
inline void add_newtonian(A& sum, const Vec3& source, const Vec3& target, double mass) {
    const Vec3 d = source - target;
    sum.add(d, mass, A::factor(d, 0.0, KernelKind::Plummer));
}

// Evaluate gravity from source particles at arbitrary target positions.
template <typename A, typename Positions, typename Masses, typename Output>
static void sum_targets(const Positions& positions, Masses masses, ScalarView softenings,
                        Vec3View targets, std::optional<KernelKind> kernel, Output* out,
                        ParticleTargets particles = {}) {
    const std::size_t n_src = positions.size();
    const std::size_t n_tgt = targets.size();
    if (!n_src || !n_tgt) return;

    const bool has_softening = softenings && kernel.has_value();
    const KernelKind kernel_kind = kernel.value_or(KernelKind::Plummer);
    if (has_softening) softenings.check_lengths(n_src);

#ifdef _OPENMP
    const int threads = detail::direct_target_threads(n_src, n_tgt, omp_get_max_threads());
#endif
    if constexpr (std::is_pointer_v<Masses>) {
        // Share packed source reads (and float promotions) across two point
        // queries. Each sum still visits sources in order. An odd trailing
        // point uses the same scalar pair factor.
        if (n_tgt >= 2 && !particles.source_indices && !particles.softenings && !particles.box_size) {
#pragma omp parallel for if(threads > 1) num_threads(threads) schedule(static)
            for (std::ptrdiff_t t = 0; t < static_cast<std::ptrdiff_t>(n_tgt / 2); ++t) {
                const auto i = 2 * static_cast<std::size_t>(t);
                const Vec3 first = targets[i], second = targets[i+1];
                A a, b;
                if (has_softening) {
                    for (std::size_t j = 0; j < n_src; ++j) {
                        const Vec3 source = positions[j];
                        const double mass = masses[j], h = softenings[j];
                        // Evaluate both softened factors before updating either
                        // sum. Each target still receives sources in row order.
                        const Vec3 d1 = source - first, d2 = source - second;
                        const auto f1 = A::factor(d1, h, kernel_kind);
                        const auto f2 = A::factor(d2, h, kernel_kind);
                        a.add(d1, mass, f1);
                        b.add(d2, mass, f2);
                    }
                } else {
                    for (std::size_t j = 0; j < n_src; ++j) {
                        const Vec3 source = positions[j];
                        const double mass = masses[j];
                        add_newtonian(a, source, first, mass);
                        add_newtonian(b, source, second, mass);
                    }
                }
                store_result(out, i, a.finish());
                store_result(out, i+1, b.finish());
            }
            if (n_tgt % 2) {
                const Vec3 last = targets[n_tgt-1];
                A sum;
                for (std::size_t j = 0; j < n_src; ++j)
                    add_displacement(sum, positions[j] - last, masses[j], has_softening ? softenings[j] : 0.0, kernel_kind);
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
        const auto i = static_cast<std::size_t>(t);
        const Vec3 tgt = targets[i];
        const auto skip = particles.source_indices ? static_cast<size_t>(particles.source_indices[i]) : NO_INDEX;
        const double ht = particles.softenings ? particles.softenings[i] : 0.0;
        const double box = particles.box_size;
        if (box > 0.0) {
            for (std::size_t j = 0; j < n_src; ++j) {
                if (j == skip) continue;
                Vec3 d = positions[j] - tgt;
                for (int k = 0; k < 3; ++k) d[k] -= box * std::round(d[k] / box);
                const double h = has_softening ? std::max(softenings[j], ht) : ht;
                add_displacement(acc, d, masses[j], h, kernel_kind);
            }
        } else if (!has_softening && !ht && skip == NO_INDEX) {
            for (std::size_t j = 0; j < n_src; ++j)
                add_newtonian(acc, positions[j], tgt, masses[j]);
        } else {
            for (std::size_t j = 0; j < n_src; ++j) {
                if (j == skip) continue;
                const double h = has_softening ? std::max(softenings[j], ht) : ht;
                add_displacement(acc, positions[j] - tgt, masses[j], h, kernel_kind);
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

template<class A, class Output>
static void direct_into(Vec3View positions, ScalarView masses, ScalarView softenings,
                        std::optional<Vec3View> targets, std::optional<KernelKind> kernel, Output* out,
                        ParticleTargets particles = {}) {
    auto run = [&](auto xyz, auto weights) {
        if (targets) sum_targets<A>(xyz, weights, softenings, *targets, kernel, out, particles);
        else sum_self<A>(xyz, weights, softenings, kernel, out);
    };
    if (positions.packed_double() && masses.packed_double())
        run(PackedPositions<double>{positions.packed_double(), positions.size()}, masses.packed_double());
    else if (positions.packed_float() && masses.packed_float())
        run(PackedPositions<float>{positions.packed_float(), positions.size()}, masses.packed_float());
    else
        run(positions, masses);
}

// Keep the two ordinary sums as compact as the separate scalar walks.
// Both directions of a symmetric pair share a single radius.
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

// The direct walker uses source - target. Field uses target - source.
template<class Sum, bool Tidal>
struct JointAccumulator {
    Sum value;
    static Radial factor(const Vec3& d, double h, KernelKind law) {
        return particle_green(d,h,law,Tidal);
    }
    void add(const Vec3& d, double mass, const Radial& radial) {
        if (mass != 0.0) value.add(-d,mass,radial,Tidal);
    }
    Sum& finish() { return value; }
};

template<class Sum>
inline void store_result(FieldOutput* out, size_t i, Sum& value) {
    value.store(*out,i);
}

template<class Sum>
static void joint_field(Sources s, Vec3View points, ParticleTargets targets, FieldOutput out) {
    std::optional<Vec3View> queries;
    if (!s.is_self(points,targets)) queries = points;
    if (out.tidal)
        direct_into<JointAccumulator<Sum,true>>(s.positions,s.masses,s.lengths,queries,s.law,&out,targets);
    else if constexpr (std::is_same_v<Sum,Field>)
        direct_into<PotentialAndForce>(s.positions,s.masses,s.lengths,queries,s.law,&out,targets);
    else
        direct_into<JointAccumulator<Sum,false>>(s.positions,s.masses,s.lengths,queries,s.law,&out,targets);
}

void direct_field(Sources s, Vec3View points, ParticleTargets targets, FieldOutput out, bool compensated) {
    if (!s.positions.size()) {
        for (size_t i = 0; i < points.size(); ++i) Field{}.store(out,i);
        return;
    }
    if (compensated) joint_field<CompensatedField>(s,points,targets,out);
    else joint_field<Field>(s,points,targets,out);
}

void direct_accelerations_into(Vec3View positions, ScalarView masses, ScalarView softenings,
                               std::optional<Vec3View> targets, std::optional<KernelKind> kernel, double* out,
                               ParticleTargets particles) {
    direct_into<AccelAccumulator>(positions, masses, softenings, targets, kernel, out, particles);
}

void direct_potentials_into(Vec3View positions, ScalarView masses, ScalarView softenings,
                            std::optional<Vec3View> targets, std::optional<KernelKind> kernel, double* out,
                            ParticleTargets particles) {
    direct_into<PotAccumulator>(positions, masses, softenings, targets, kernel, out, particles);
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
