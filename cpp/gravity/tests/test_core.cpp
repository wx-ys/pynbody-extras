#include <cstdio>
#include <cstring>
#include <type_traits>
#include <cstdlib>
#include <cmath>
#include <vector>
#include <algorithm>
#include <optional>
#include <stdexcept>
#ifdef _OPENMP
#include <omp.h>
#endif
#include "gravity/vec3.hpp"
#include "gravity/common.hpp"
#include "gravity/kernel.hpp"
#include "gravity/field.hpp"
#include "gravity/periodic.hpp"
#include "gravity/mesh.hpp"
#include "gravity/fmm.hpp"
#include "gravity/direct.hpp"
#include "gravity/octree.hpp"
#include "gravity/traversal.hpp"
#include "gravity/multipole/moment.hpp"
#include "gravity/multipole/derivatives.hpp"
#include "gravity/multipole/eval.hpp"
#include "gravity/multipole/local.hpp"

static int failures = 0;
#define CHECK(cond) \
    do { if (!(cond)) { std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); ++failures; } } while (0)
#define CHECK_NEAR(a, b, tol) \
    do { double _a = (a), _b = (b); if (!(std::fabs(_a - _b) <= (tol))) { \
        std::fprintf(stderr, "FAIL %s:%d: |%g - %g| > %g\n", __FILE__, __LINE__, _a, _b, (double)(tol)); ++failures; } } while (0)

// The array-layout comparison in test_translate_vs_direct relies on MultipoleMoment
// being exactly 56 contiguous doubles in field order.
static_assert(std::is_trivially_copyable_v<gravity::MultipoleMoment>);
static_assert(sizeof(gravity::MultipoleMoment) == 56 * sizeof(double),
              "MultipoleMoment must be 56 contiguous doubles");

static void test_vec3() {
    gravity::Vec3 a(1.0, 2.0, 3.0), b(4.0, 5.0, 6.0);
    gravity::Vec3 c = a + b;
    CHECK(c.x == 5.0 && c.y == 7.0 && c.z == 9.0);
    CHECK(a[0] == 1.0 && a[1] == 2.0 && a[2] == 3.0);
    CHECK_NEAR(gravity::norm2(a), 14.0, 1e-12);
    CHECK_NEAR(gravity::dot3(a, b), 32.0, 1e-12);
}

static void test_common() {
    CHECK_NEAR(gravity::inv_r_from_r2(4.0), 0.5, 1e-12);
    double ir, ir3;
    gravity::inv_r_and_inv_r3_from_r2(4.0, ir, ir3);
    CHECK_NEAR(ir, 0.5, 1e-12);
    CHECK_NEAR(ir3, 0.125, 1e-12);
    CHECK(gravity::R2_TINY > 0.0);
    CHECK(gravity::NO_INDEX == std::numeric_limits<size_t>::max());
    CHECK(!gravity::timing_enabled()); // GRAVITY_TIMING unset in the test environment
}

static void test_kernel() {
    using namespace gravity;
    CHECK_NEAR(kernel_potential_per_unit_mass(KernelKind::Plummer, 1.0, 0.0), -1.0, 1e-12);
    CHECK_NEAR(kernel_potential_per_unit_mass(KernelKind::Plummer, 0.0, 0.1), 0.0, 1e-15);
    CHECK_NEAR(kernel_potential_per_unit_mass(KernelKind::Plummer, 3.0, 4.0), -1.0/5.0, 1e-12);
    CHECK_NEAR(kernel_accel_factor(KernelKind::Plummer, 2.0, 0.0), 1.0/8.0, 1e-12);
    CHECK_NEAR(kernel_potential_per_unit_mass(KernelKind::CubicSplineW2, 2.0, 1.0), -1.0/2.0, 1e-12); // u>=1 -> -1/u
    CHECK(multipole_min_separation_factor(KernelKind::Plummer) == 2.8);
    CHECK(multipole_min_separation_factor(KernelKind::CubicSplineW2) == 1.0);
    CHECK(multipole_soft_ok(KernelKind::Plummer, 3.0, 1.0));   // 3 > 2.8*1
    CHECK(!multipole_soft_ok(KernelKind::Plummer, 2.0, 1.0));  // 2 < 2.8
}

static void test_moment() {
    using namespace gravity;
    // Two unit-mass particles at (1,0,0) and (-1,0,0), center origin.
    std::vector<Vec3> pos = {Vec3(1,0,0), Vec3(-1,0,0)};
    std::vector<size_t> idx = {0, 1};
    MultipoleMoment m = MultipoleMoment::from_points(pos, nullptr, idx, Vec3(0,0,0), 5);
    CHECK_NEAR(m.m000, 2.0, 1e-12);
    CHECK_NEAR(m.m100, 0.0, 1e-12);   // dipole vanishes by symmetry
    CHECK_NEAR(m.m200, 1.0, 1e-12);   // 0.5*(1+1)
    CHECK_NEAR(m.m020, 0.0, 1e-12);
    CHECK_NEAR(m.m002, 0.0, 1e-12);
    // translate: shift by (5,0,0). Mass-conservation: m000 unchanged.
    MultipoleMoment t = translate_multipole(m, Vec3(5,0,0), 5);
    CHECK_NEAR(t.m000, 2.0, 1e-12);
    // from_points about shifted center should match translated moment's m100.
    MultipoleMoment m2 = MultipoleMoment::from_points(pos, nullptr, idx, Vec3(5,0,0), 5);
    CHECK_NEAR(t.m100, m2.m100, 1e-10);
    CHECK_NEAR(t.m200, m2.m200, 1e-10);
}

static void test_derivatives() {
    using namespace gravity;
    // Monopole: d000 = 1/r at displacement (3,0,0), eps2=0.
    auto d1 = PotentialDerivatives1::new_derivatives(3.0, 0.0, 0.0, 0.0);
    CHECK_NEAR(d1.d000, 1.0/3.0, 1e-12);
    CHECK_NEAR(d1.d100, -1.0/9.0, 1e-12);  // d(1/r)/dx = -x/r^3
    CHECK_NEAR(d1.d010, 0.0, 1e-12);
    // Full order-5 with eps2: r2 = 3^2+4^2 = 25 -> r=5, d000 = 1/sqrt(25)=0.2
    auto d5 = PotentialDerivatives::new_derivatives(3.0, 4.0, 0.0, 0.0, 5);
    CHECK_NEAR(d5.d000, 0.2, 1e-12);
    CHECK_NEAR(d5.d100, -3.0/125.0, 1e-12); // -x/r^3 = -3/125
}

static void test_eval() {
    using namespace gravity;
    // Single unit mass at origin; monopole moment about origin; target at (2,0,0).
    // The treewalk evaluates derivatives at displacement (COM - target), i.e.
    // source-minus-target, so here the derivative displacement is (-2,0,0).
    std::vector<Vec3> pos = {Vec3(0,0,0)};
    std::vector<size_t> idx = {0};
    MultipoleMoment full = MultipoleMoment::from_points(pos, nullptr, idx, Vec3(0,0,0), 5);
    PotentialDerivatives d = PotentialDerivatives::new_derivatives(-2.0, 0.0, 0.0, 0.0, 5);
    CHECK_NEAR(gravity_potential_multipole(full, d, 0), -0.5, 1e-12);   // -1/r
    CHECK_NEAR(gravity_potential_multipole(full, d, 5), -0.5, 1e-12);
    Vec3 a = gravity_accel_multipole(full, d, 5);
    CHECK_NEAR(a.x, -0.25, 1e-12);   // -m000*d100 = -1*(+0.25); d100 = -(-2)/8
    CHECK_NEAR(a.y, 0.0, 1e-12);
    CHECK_NEAR(a.z, 0.0, 1e-12);
    // Moment2 translate invariance: a pure monopole stays m000 under shift.
    Moment2 m2(full);
    Moment2 t2 = MultipoleEval<2>::translate(m2, Vec3(3,0,0));
    CHECK_NEAR(t2.m000, 1.0, 1e-12);
}

static void test_direct_target_threads() {
    using gravity::detail::direct_target_threads;
    // A 32-radius midplane query has 128 independent targets.
    CHECK(direct_target_threads(8191, 128, 16) == 1);
    CHECK(direct_target_threads(8192, 128, 16) == 4);
    CHECK(direct_target_threads(24000, 128, 1) == 1);
    CHECK(direct_target_threads(24000, 128, 4) == 4);
    CHECK(direct_target_threads(1, 511, 8) == 1);
    CHECK(direct_target_threads(1, 512, 8) == 8);
    CHECK(direct_target_threads(gravity::NO_INDEX, 32, 64) == 4);
    CHECK(direct_target_threads(56557, 128, 16) == 4);
    CHECK(direct_target_threads(56557, 511, 2) == 2);
    CHECK(direct_target_threads(gravity::NO_INDEX, 31, 64) == 1);
    CHECK(direct_target_threads(gravity::NO_INDEX, 1, 64) == 1);
#ifdef _OPENMP
    using namespace gravity;
    std::vector<Vec3> sources(8192), targets(128);
    std::vector<double> eps(sources.size(), 0.125);
    for (size_t i = 0; i < sources.size(); ++i) sources[i] = Vec3(i * 0.001, -0.5, 0.25);
    for (size_t i = 0; i < targets.size(); ++i) targets[i] = Vec3(0.0, i * 0.01, -0.25);
    const int saved = omp_get_max_threads();
    omp_set_num_threads(1);
    const auto a = direct_accelerations_at_points(sources, nullptr, targets);
    const auto p = direct_potentials_kernel_at_points(sources, nullptr, eps.data(), targets, KernelKind::Plummer);
    omp_set_num_threads(4);
    const auto b = direct_accelerations_at_points(sources, nullptr, targets);
    const auto q = direct_potentials_kernel_at_points(sources, nullptr, eps.data(), targets, KernelKind::Plummer);
    omp_set_num_threads(saved);
    CHECK(p == q);
    for (size_t i = 0; i < targets.size(); ++i) {
        CHECK(a[i].x == b[i].x && a[i].y == b[i].y && a[i].z == b[i].z);
    }
#endif
}

static void test_direct() {
    using namespace gravity;
    // Particle 0 sees particle 1 at distance 2 -> phi = -1*1/2. Self excluded.
    std::vector<Vec3> pos = {Vec3(1,0,0), Vec3(-1,0,0)};
    double ones[2] = {1.0, 1.0};
    auto acc = direct_accelerations(pos, ones);
    // acceleration on particle 0 from particle 1: m*x/r^3 = 1*(-2)/8 = -0.25
    CHECK_NEAR(acc[0].x, -0.25, 1e-12);
    CHECK_NEAR(acc[0].y, 0.0, 1e-12);
    CHECK_NEAR(acc[1].x, 0.25, 1e-12);
    auto pot = direct_potentials(pos, ones);
    CHECK_NEAR(pot[0], -0.5, 1e-12);
    CHECK_NEAR(pot[1], -0.5, 1e-12);
    // At-points: query at origin.
    std::vector<Vec3> q = {Vec3(0,0,0)};
    auto acc_q = direct_accelerations_at_points(pos, ones, q);
    CHECK_NEAR(acc_q[0].x, 0.0, 1e-12); // symmetric
    auto pot_q = direct_potentials_at_points(pos, ones, q);
    CHECK_NEAR(pot_q[0], -2.0, 1e-12);  // -1/1 - 1/1
}

static void test_direct_buffers() {
    using namespace gravity;
    const float xyz[] = {1, 2, 3, 4, 5, 6, 7, 8, 9};
    const Vec3View sources(xyz + 8, 3, -3, -1);
    const std::vector<Vec3> dense = {{9, 8, 7}, {6, 5, 4}, {3, 2, 1}};
    const float weights[] = {2, 4, 8};
    const ScalarView masses(weights + 2, -1);
    const double ordered[] = {8, 4, 2};
    const std::vector<Vec3> targets = {{2, 3, 4}, {1, 0, 0}};

    // A guard on either end catches off-by-one writes and covers empty calls.
    const auto check = [](Vec3View pos, ScalarView mass, ScalarView eps, std::optional<Vec3View> points,
                          std::optional<KernelKind> kernel, const std::vector<Vec3>& acc,
                          const std::vector<double>& pot) {
        constexpr double guard = 321.5;
        std::vector<double> a(3 * acc.size() + 2, guard), p(pot.size() + 2, guard);
        direct_accelerations_into(pos, mass, eps, points, kernel, a.data() + 1);
        direct_potentials_into(pos, mass, eps, points, kernel, p.data() + 1);
        CHECK(a.front() == guard && a.back() == guard);
        CHECK(p.front() == guard && p.back() == guard);
        for (size_t i = 0; i < acc.size(); ++i) {
            CHECK(p[1 + i] == pot[i]);
            for (int j = 0; j < 3; ++j) CHECK(a[1 + 3 * i + j] == acc[i][j]);
        }
    };
    check(sources, masses, {}, std::nullopt, std::nullopt,
          direct_accelerations(dense, ordered), direct_potentials(dense, ordered));
    const float h = 0.25f;
    const double ones[] = {1, 1, 1}, lengths[] = {h, h, h};
    const auto kernel = KernelKind::Plummer;
    check(sources, {}, ScalarView(&h, 0), Vec3View(targets), kernel,
          direct_accelerations_kernel_at_points(dense, ones, lengths, targets, kernel),
          direct_potentials_kernel_at_points(dense, ones, lengths, targets, kernel));
    const Vec3View empty(xyz, 0, 3, 1);
    check(empty, {}, {}, std::nullopt, std::nullopt, {}, {});
    check(empty, {}, {}, Vec3View(targets), std::nullopt, {}, {});
    check(sources, {}, {}, empty, std::nullopt, {}, {});
}

template<class T>
static void test_point_query_layouts() {
    using namespace gravity;
    // Pairing targets in the packed loop must give the same rounded sums as
    // the strided path. An odd batch also exercises the trailing scalar sum.
    constexpr size_t n = 257, count = 65;
    std::vector<T> pos(3*n), strided(6*n), mass(n);
    std::vector<double> h(n), points(3*count);
    unsigned seed = 456;
    const auto draw = [&]() {
        seed = seed * 1664525u + 1013904223u;
        return seed / 4294967296.0;
    };
    for (size_t i = 0; i < pos.size(); ++i) pos[i] = strided[2*i] = static_cast<T>(draw() - 0.5);
    for (auto& v : points) v = draw() - 0.5;
    for (auto& m : mass) m = static_cast<T>(draw());
    for (auto& v : h) v = 0.25 * draw();
    const Vec3View packed(pos.data(), n, 3, 1), view(strided.data(), n, 6, 2), targets(points.data(), count);
    const ScalarView weights(mass.data(), 1);
    for (auto kernel : {std::optional<KernelKind>{}, std::optional{KernelKind::Plummer},
                        std::optional{KernelKind::CubicSplineW2}}) {
        const ScalarView lengths(kernel ? h.data() : nullptr);
        std::vector<double> a(3*count), b(3*count), p(count), q(count);
        direct_accelerations_into(packed, weights, lengths, targets, kernel, a.data());
        direct_accelerations_into(view, weights, lengths, targets, kernel, b.data());
        direct_potentials_into(packed, weights, lengths, targets, kernel, p.data());
        direct_potentials_into(view, weights, lengths, targets, kernel, q.data());
        CHECK(a == b);
        CHECK(p == q);
    }
}

static void test_octree() {
    using namespace gravity;
    // 20 random-ish particles, leaf_capacity=4, order=2.
    std::vector<Vec3> pos;
    for (int i = 0; i < 20; ++i) pos.push_back(Vec3((i*7)%11 / 10.0, (i*13)%17 / 10.0, (i*5)%9 / 10.0));
    std::vector<double> masses(20, 1.0);
    Octree tree = Octree::build(pos, masses.data(), 4, 2);
    // Every node is either a leaf (children absent) or has valid children.
    for (const auto& node : tree.nodes) {
        if (node.children.has_value()) {
            for (size_t c : *node.children) {
                CHECK(c == NO_INDEX || c < tree.nodes.size());
            }
        } else {
            CHECK(!node.indices.empty());
        }
    }
    CHECK(tree.nodes.size() >= 1);
    CHECK(tree.bh.has_value());
    CHECK(!tree.hmax.has_value());
    CHECK(!tree.hmin.has_value());
    CHECK(tree.multipoles.has_value()); // order 2
    CHECK_NEAR((*tree.bh)[0].mass, 20.0, 1e-12); // root mass = sum
}

static void test_octree_limits() {
    using namespace gravity;
    // These distinct positions separate after ~100 splits. Keep an oversized
    // terminal leaf instead of recursing to arbitrary depth for such clusters.
    const std::vector<Vec3> pos{{0, 0, 0}, {1e-30, 0, 0}, {1, 0, 0}};
    Octree tree = Octree::build(pos, nullptr, 1, 0);
    CHECK(tree.nodes.size() <= 67);
    CHECK(tree.bh_payload().front().mass == 3);
    try {
        Octree::from_owned(pos, std::vector<double>{1}, std::nullopt, 1, 0, KernelKind::Plummer);
        CHECK(false);
    } catch (const std::invalid_argument&) {}
    try {
        tree.set_masses(std::vector<double>{1, 2});
        CHECK(false);
    } catch (const std::invalid_argument&) {}
    CHECK(!tree.masses.has_value());
    const auto identical = Octree::build(std::vector<Vec3>(10, Vec3(1, 2, 3)), nullptr, 1, 3);
    CHECK(identical.nodes.size() == 1 && identical.nodes.front().indices.size() == 10);
    CHECK(identical.bh_payload().front().mass == 10);
}

static void test_softening_updates() {
    using namespace gravity;
    const std::vector<Vec3> pos = {{-1, 0, 0}, {1, 0, 0}, {30, 0, 0}};
    Octree tree = Octree::build(pos, nullptr, 1, 3);
    const auto* mass_payload = tree.bh_payload().data();
    const std::vector<double> first = {120, 0.25, 0.125};
    tree.set_softenings(first);
    CHECK(tree.hmax && tree.hmax->front() == 120);
    CHECK(tree.hmin && tree.hmin->front() == 0.125);
    const auto previous = tree.hmax;
    const auto previous_min = tree.hmin;
    try {
        tree.set_softenings(std::vector<double>{0.1});
        CHECK(false);
    } catch (const std::invalid_argument&) {
        CHECK(tree.softenings == first && tree.hmax == previous);
        CHECK(tree.hmin == previous_min);
    }
    const std::vector<double> second = {0.125, 0.25, 3};
    tree.set_softenings(second);
    Octree fresh = Octree::from_owned(pos, std::nullopt, second, 1, 3, KernelKind::Plummer);
    fresh.build_mass_payload();
    CHECK(tree.hmax == fresh.hmax);
    CHECK(tree.hmin == fresh.hmin);
    tree.set_softenings(std::nullopt);
    CHECK(!tree.softenings && !tree.hmax);
    CHECK(!tree.hmin);
    CHECK(tree.bh_payload().data() == mass_payload);
}

static void test_traversal() {
    using namespace gravity;
    // n=256, theta=0.0 forces full leaf traversal; must match direct to 1e-10.
    // Matches gravity_tests.rs config: positions in [-0.5,0.5], masses in [0.5,1.5],
    // leaf_capacity=32.
    const size_t n = 256;
    std::vector<Vec3> pos(n);
    std::vector<double> mass(n);
    unsigned s = 12345u;
    auto rnd = [&s]() { s = s * 1664525u + 1013904223u; return (double)(s >> 8) / 16777216.0; };
    for (size_t i = 0; i < n; ++i) pos[i] = Vec3(rnd() - 0.5, rnd() - 0.5, rnd() - 0.5);
    for (size_t i = 0; i < n; ++i) mass[i] = 0.5 + rnd();
    Octree tree = Octree::build(pos, mass.data(), 32, 2);
    std::vector<Vec3> acc_t(n), acc_d;
    tree.compute_accelerations(0.0, acc_t);
    acc_d = direct_accelerations(pos, mass.data());
    for (size_t i = 0; i < n; ++i) {
        CHECK_NEAR(acc_t[i].x, acc_d[i].x, 1e-10);
        CHECK_NEAR(acc_t[i].y, acc_d[i].y, 1e-10);
        CHECK_NEAR(acc_t[i].z, acc_d[i].z, 1e-10);
    }
    std::vector<double> pot_t(n), pot_d;
    tree.compute_potentials(0.0, pot_t);
    pot_d = direct_potentials(pos, mass.data());
    for (size_t i = 0; i < n; ++i) CHECK_NEAR(pot_t[i], pot_d[i], 1e-10);
}

static void test_traversal_buffers() {
    using namespace gravity;
    const std::vector<Vec3> sources = {{1, 2, 3}, {3, -2, 2}, {-3, -4, 1}};
    Octree tree = Octree::from_owned(sources, std::vector<double>{3, 2, 1},
                                     std::vector<double>{0.5, 0.25, 0.75}, 1, 3, KernelKind::Plummer);
    tree.build_mass_payload();
    constexpr double theta = 0.6;
    // Include an empty buffer and cross the OpenMP threshold for external targets.
    for (const size_t rows : {sources.size(), size_t(0), size_t(1025)}) {
        constexpr double sentinel = 9876.5;
        std::vector<double> xyz(3 * rows + 2, sentinel), phi(rows + 2, sentinel);
        std::vector<Vec3> accelerations(rows + 1, Vec3(sentinel, sentinel, sentinel));
        std::vector<double> potentials(rows + 1, sentinel);
        if (rows == sources.size()) {
            tree.compute_accelerations(theta, accelerations);
            tree.compute_potentials(theta, potentials);
            compute_accelerations_into(tree, theta, xyz.data() + 1);
            compute_potentials_into(tree, theta, phi.data() + 1);
        } else {
            std::vector<Vec3> targets(rows);
            std::vector<double> packed(3 * rows);
            for (size_t i = 0; i < rows; ++i) {
                targets[i] = Vec3(0.01 * i, 2.1, 3.25);
                for (int j = 0; j < 3; ++j) packed[3 * i + j] = targets[i][j];
            }
            tree.accelerations_at_points(targets, theta, accelerations);
            tree.potentials_at_points(targets, theta, potentials);
            const Vec3View points(packed.data(), rows);
            accelerations_at_points_into(tree, points, theta, xyz.data() + 1);
            potentials_at_points_into(tree, points, theta, phi.data() + 1);
        }
        CHECK(xyz.front() == sentinel && xyz.back() == sentinel);
        CHECK(phi.front() == sentinel && phi.back() == sentinel);
        CHECK(accelerations.size() == rows + 1 && accelerations.back().x == sentinel);
        CHECK(potentials.size() == rows + 1 && potentials.back() == sentinel);
        for (size_t i = 0; i < rows; ++i) {
            CHECK(phi[1 + i] == potentials[i]);
            for (int j = 0; j < 3; ++j) CHECK(xyz[1 + 3 * i + j] == accelerations[i][j]);
        }
    }
}

static void test_translate_vs_direct() {
    using namespace gravity;
    unsigned s = 999u;
    auto rnd = [&s]() { s = s*1664525u + 1013904223u; return (double)(s >> 8) / 16777216.0; };
    std::vector<Vec3> pos(200);
    for (auto& p : pos) p = Vec3(rnd(), rnd(), rnd());
    std::vector<double> mass(200);
    for (auto& m : mass) m = rnd();
    std::vector<size_t> idx(200);
    for (size_t i = 0; i < 200; ++i) idx[i] = i;
    Vec3 B(0.3, 0.4, 0.5), A(0.8, -0.2, 0.1);
    MultipoleMoment aboutB = MultipoleMoment::from_points(pos, mass.data(), idx, B, 5);
    MultipoleMoment translated = translate_multipole(aboutB, A - B, 5);
    MultipoleMoment aboutA = MultipoleMoment::from_points(pos, mass.data(), idx, A, 5);
    double t[56], a[56];
    std::memcpy(t, &translated, sizeof(t));
    std::memcpy(a, &aboutA, sizeof(a));
    for (int i = 0; i < 56; ++i) CHECK_NEAR(t[i], a[i], 1e-10);
}

static void test_single_node_far_field() {
    using namespace gravity;
    // 4000 particles in [-0.1,0.1]^3, masses in [0.1, 1.0]; 400 targets at r in [20,30].
    unsigned s = 7u;
    auto rnd = [&s]() { s = s*1664525u + 1013904223u; return (double)(s >> 8) / 16777216.0; };
    const size_t n = 4000;
    std::vector<Vec3> pos(n);
    std::vector<double> mass(n);
    for (size_t i = 0; i < n; ++i) pos[i] = Vec3(-0.1 + 0.2*rnd(), -0.1 + 0.2*rnd(), -0.1 + 0.2*rnd());
    for (size_t i = 0; i < n; ++i) mass[i] = 0.1 + 0.9*rnd();
    // True mass-weighted COM.
    Vec3 com(0,0,0); double mtot = 0.0;
    for (size_t i = 0; i < n; ++i) { com = com + pos[i]*mass[i]; mtot += mass[i]; }
    com.x /= mtot; com.y /= mtot; com.z /= mtot;
    std::vector<size_t> idx(n);
    for (size_t i = 0; i < n; ++i) idx[i] = i;
    MultipoleMoment m = MultipoleMoment::from_points(pos, mass.data(), idx, com, 5);

    auto direct_potential = [&](const Vec3& target) {
        double phi = 0.0;
        for (size_t i = 0; i < n; ++i) {
            Vec3 dvec = pos[i] - target;
            double r2 = norm2(dvec);
            if (r2 == 0.0) continue;
            phi += -mass[i] / std::sqrt(r2);
        }
        return phi;
    };

    std::vector<double> err_per_order[6];
    for (int q = 0; q < 400; ++q) {
        // random direction on the unit sphere
        Vec3 dir;
        do { dir = Vec3(2.0*rnd()-1.0, 2.0*rnd()-1.0, 2.0*rnd()-1.0); } while (norm2(dir) < 1e-6 || norm2(dir) > 1.0);
        double norm = std::sqrt(norm2(dir));
        double r = 20.0 + 10.0*rnd();
        Vec3 target = com + Vec3(dir.x/norm*r, dir.y/norm*r, dir.z/norm*r);

        double phi_direct = direct_potential(target);
        Vec3 dvec = com - target;   // source-minus-target, matching the treewalk
        PotentialDerivatives d = PotentialDerivatives::new_derivatives(dvec.x, dvec.y, dvec.z, 0.0, 5);
        for (int order = 0; order <= 5; ++order) {
            double phi_mp = gravity_potential_multipole(m, d, (unsigned char)order);
            double err = phi_direct != 0.0 ? std::fabs(phi_mp - phi_direct) / std::fabs(phi_direct)
                                           : std::fabs(phi_mp - phi_direct);
            err_per_order[order].push_back(err);
        }
    }
    // p90 of relative error per order must be < 1e-2 (matches the Rust assertion).
    for (int order = 0; order <= 5; ++order) {
        auto& errs = err_per_order[order];
        std::sort(errs.begin(), errs.end());
        size_t k = std::min((size_t)(errs.size() * 0.9), errs.size() - 1);
        CHECK(errs[k] < 1e-2);
    }
}

static void test_particle_targets() {
    using namespace gravity;
    const std::vector<Vec3> sources = {{0, 0, 0}, {1, 1, 1}};
    const std::vector<double> mass = {0.5, 6.0}, h = {0.1, 0.2};
    Octree tree = Octree::from_owned(sources, mass, h, 1, 3, KernelKind::Plummer);
    tree.build_mass_payload();
    const std::vector<Vec3> points = {{0, 0, 0}, {2, 2, 2}};
    const std::int64_t rows[] = {0, -1};
    const double lengths[] = {0.1, 2.0};
    double direct[6], approx[6];
    const ParticleTargets data{rows, lengths};
    direct_accelerations_into(sources, mass.data(), h.data(), Vec3View(points),
                              KernelKind::Plummer, direct, data);
    accelerations_at_points_into(tree, points, 0.7, approx, data);
    for (int i = 0; i < 6; ++i) {
        const double expected = i < 3 ? 6 / std::pow(3.04, 1.5) : -1.0 / 64 - 6 / std::pow(7.0, 1.5);
        CHECK_NEAR(direct[i], expected, 1e-14);
        CHECK_NEAR(approx[i], expected, 1e-14);
    }
    // The near source is not the target. Its term survives even if the
    // centre of mass alone would have allowed the root to be accepted.
    const std::vector<Vec3> near = {{0.01, 0, 0}, {-0.01, 0, 0}};
    const std::int64_t outside_rows[] = {-1, -1};
    const ParticleTargets external{outside_rows, nullptr};
    direct_accelerations_into(sources, mass.data(), h.data(), Vec3View(near),
                              KernelKind::Plummer, direct, external);
    accelerations_at_points_into(tree, near, 0.7, approx, external);
    for (int i = 0; i < 6; ++i) CHECK_NEAR(approx[i], direct[i], 1e-13);
}

static void test_opening_and_length_updates() {
    using namespace gravity;
    const std::vector<Vec3> corner{{0, 0, 0}, {1, 1, 1}};
    auto tree = Octree::build(corner, nullptr, 1, 3);
    const double centred = tree.nodes.front().opening_size2;
    tree.set_masses(std::vector<double>{0.05, 1.0});
    tree.build_mass_payload();
    CHECK(tree.nodes.front().opening_size2 > 2.7 * centred);
    const std::vector<Vec3> target{{0.11, -0.11, 0}};
    std::vector<Vec3> g(1);
    tree.accelerations_at_points(target, 0.7, g);
    const auto ref = direct_accelerations_at_points(corner, tree.masses->data(), target);
    for (int k = 0; k < 3; ++k) CHECK_NEAR(g[0][k], ref[0][k], 1e-13);

    const std::vector<Vec3> sources{{0, 0, -0.4}, {0, 0, 0.4}};
    auto mixed = Octree::build(sources, nullptr, 1, 3);
    const std::vector<double> h{0.2, 1.0};
    mixed.set_softenings(h);
    CHECK(mixed.length_moments.size() == mixed.nodes.size());
    CHECK_NEAR(mixed.length_moments.front().first.z, 0.384, 1e-15);
    try {
        mixed.set_softenings(std::vector<double>{1.0, -1.0});
        CHECK(false);
    } catch (const std::invalid_argument&) {
        CHECK(mixed.softenings == h);
    }
    const std::vector<Vec3> far{{0, 20, 0}};
    mixed.accelerations_at_points(far, 0.5, g);
    const double transverse = 0.4 * (std::pow(401.16, -1.5) - std::pow(400.2, -1.5));
    CHECK_NEAR(g.front().z, transverse, 2e-10);
    mixed.set_kernel(KernelKind::CubicSplineW2);
    CHECK(mixed.length_moments.empty());
    mixed.set_kernel(KernelKind::Plummer);
    mixed.accelerations_at_points(far, 0.5, g);
    CHECK_NEAR(g.front().z, transverse, 2e-10);
    mixed.set_softenings(std::vector<double>{1.0, 1.0});
    CHECK(mixed.length_moments.empty());
}

static void test_softened_node_queries() {
    using namespace gravity;
    const std::vector<Vec3> points{{0, 2.81, 0}};
    const std::vector<Vec3> sources{{0, 0, -1e-7}, {0, 0, 1e-7}};
    for (unsigned char order : {0, 3, 5}) {
        auto tree = Octree::build(sources, nullptr, 1, order);
        for (double h : {1.0, 0.2, 0.0}) {
            tree.set_softenings(std::vector<double>{h, h});
            std::vector<Vec3> g(1);
            std::vector<double> phi(1);
            tree.accelerations_at_points(points, 0.5, g);
            tree.potentials_at_points(points, 0.5, phi);
            const double r2 = 2.81 * 2.81 + h * h + 1e-14;
            CHECK_NEAR(g[0].y, -2 * 2.81 / std::pow(r2, 1.5), 1e-14);
            CHECK_NEAR(phi[0], -2 / std::sqrt(r2), 1e-14);
        }
    }
}

static void test_screened_kernel() {
    using namespace gravity;
    constexpr double alpha = 2.25, h = 0.73;
    // Smooth self subtraction, including transverse tidal eigenvalues.
    const auto central = short_green({}, h, KernelKind::CubicSplineW2, alpha, true, true);
    const auto softened = short_green({}, h, KernelKind::CubicSplineW2, alpha, false, true);
    CHECK_NEAR(central.g, -2*alpha/std::sqrt(std::acos(-1.0)), 1e-14);
    CHECK_NEAR(softened.g - central.g, 2.8/h, 1e-14);
    CHECK_NEAR(softened.d1 - central.d1, -32/(3*h*h*h), 1e-13);
    for (double r : {0.13, 0.5*h, h, 1.2}) {
        for (auto law : {KernelKind::Plummer, KernelKind::CubicSplineW2}) {
            const auto sample = [&](double x) {
                return short_green({x,0,0}, h, law, alpha, false, true);
            };
            const double dx = 1e-6;
            const auto left = sample(r-dx), mid = sample(r), right = sample(r+dx);
            CHECK_NEAR((right.g-left.g)/(2*dx), r*mid.d1, 2e-8);
            CHECK_NEAR((right.d1-left.d1)/(2*dx), r*mid.d2, 2e-7);
        }
    }
}

static void test_cartesian_translations() {
    using namespace gravity;
    using namespace gravity::cartesian;
    const Vec3 x{-0.98,1.74,0.52};
    const double h2 = 0.1;
    const double q2 = norm2(x)+h2+R2_TINY;
    double radial[6] = {1.0/std::sqrt(q2)};
    for (int i = 1; i <= 5; ++i) radial[i] = -(2*i-1)*radial[i-1]/q2;
    for (int p = 2; p <= 5; ++p) {
        const auto ref = pack(PotentialDerivatives::new_derivatives(x.x,x.y,x.z,h2,p));
        const auto d = pack(PotentialDerivatives::from_radial(x.x,x.y,x.z,radial,p));
        for (int i = 0; i < count(p); ++i) {
            CHECK_NEAR(d[i],ref[i],5e-14);
            const auto a = powers[i];
            CHECK(basis.index[a.x][a.y][a.z] == i);
        }
        // Shifting a polynomial never changes its value or derivatives
        // evaluated at the same physical point.
        const Vec3 u{-0.1,0.04,0.05}, v{0.03,0.09,-0.01};
        Local shifted{};
        descend(shifted,d,u,p);
        Field left, right;
        evaluate(left,d,u+v,p,true);
        evaluate(right,shifted,v,p,true);
        CHECK_NEAR(left.phi,right.phi,1e-14);
        for (int i = 0; i < 3; ++i) CHECK_NEAR(left.acc[i],right.acc[i],1e-14);
        for (int i = 0; i < 6; ++i) CHECK_NEAR(left.tensor[i],right.tensor[i],1e-14);
    }
}

static void test_dual_tree() {
    using namespace gravity;
    std::vector<Vec3> x;
    std::vector<double> masses;
    std::vector<std::int64_t> rows;
    for (int i = 0; i < 64; ++i) {
        x.emplace_back((i < 32 ? -1 : 1) + 0.001*(i%8), 0.003*(i%5), -0.001*(i%11));
        masses.push_back(1+0.01*i);
        rows.push_back(i);
    }
    auto tree = Octree::build(x,masses.data(),4,5);
    std::vector<double> phi(x.size()), acc(3*x.size());
    std::vector<double> joint_phi(x.size()), joint_acc(3*x.size());
    compute_potentials_into(tree,0.55,phi.data());
    compute_accelerations_into(tree,0.55,acc.data());
    tree_field(tree,std::nullopt,0.55,joint_phi.data(),joint_acc.data());
    CHECK(phi == joint_phi && acc == joint_acc);
    tree_field(tree,x,0.55,joint_phi.data(),joint_acc.data(),{rows.data()});
    CHECK(phi == joint_phi && acc == joint_acc);
    const auto counts = multipole_walk(tree,x,{rows.data()},WalkOptions{}, {phi.data(),acc.data(),nullptr},true);
    CHECK(counts.far > 0 && counts.pairs > 0);
    CHECK(counts.shifts > 0 && counts.evaluated == x.size());
    Vec3 net;
    double total = 0;
    for (size_t i = 0; i < x.size(); ++i) {
        CHECK(std::isfinite(phi[i]) && phi[i] < 0);
        const Vec3 f = Vec3{acc[3*i],acc[3*i+1],acc[3*i+2]}*masses[i];
        net += f;
        total += std::sqrt(norm2(f));
    }
    CHECK(std::sqrt(norm2(net)) < 1e-14*total);
    // Verify every retained derivative against full M2L. The singleton
    // receiver can drop unused rows but never degree-p source moments.
    using namespace cartesian;
    for (int order = 2; order <= 5; ++order) {
        const auto src = Octree::build(x,masses.data(),4,order);
        for (double alpha : {0.0, 0.19}) {
            for (bool tidal : {false, true}) {
                Local cell{}, singleton{};
                const Vec3 offset{4.5,2.7,-1.25};
                interact(cell,src,0,offset,0.03,alpha,order,Receiver::Cell,tidal);
                interact(singleton,src,0,offset,0.03,alpha,order,Receiver::Centre,tidal);
                for (int i = 0; i < count(tidal ? 2 : 1); ++i)
                    CHECK_NEAR(singleton[i],cell[i],1e-15);
                for (int i = count(tidal ? 2 : 1); i < count(order); ++i)
                    CHECK(singleton[i] == 0.0);
            }
        }
    }
}

static void test_mesh_curve() {
    using namespace gravity;
    // Cubic B-splines reproduce a quadratic plus a constant offset.
    constexpr int n = 12;
    std::vector<double> potential(n*n*n);
    for (int x = 0; x < n; ++x)
        for (int y = 0; y < n; ++y)
            for (int z = 0; z < n; ++z)
                potential[(x*n+y)*n+z] = x*x + 3*y*z;
    const std::vector<Vec3> points{{3.25,5.375,8.0}};
    double values[10];
    sample({n,4},points,potential.data(),1,false,values,2);
    const Vec3 p = points[0];
    double ref[] = {p.x*p.x+1.0/3+3*p.y*p.z,2*p.x,3*p.z,3*p.y,2,0,0,0,3,0};
    for (int i = 0; i < 10; ++i) CHECK(std::abs(values[i]-ref[i]) < 1e-12);
}

static void test_boundary_roundoff() {
    using gravity::closest_delta;
    for (const double p : {-1.5,-0.5,0.5,1.5}) {
        CHECK(closest_delta(p,0.0,1.0) == std::copysign(0.5,-p));
        // All four differences round to exactly the same value as p.
        CHECK(closest_delta(p,1.0e-17,1.0) == 0.5);
        CHECK(closest_delta(p,-1.0e-17,1.0) == -0.5);
        CHECK(closest_delta(1.0e-17,p,1.0) == -0.5);
        CHECK(closest_delta(-1.0e-17,p,1.0) == 0.5);
    }
    CHECK(closest_delta(2.0e-17,1.0,1.0) == 2.0e-17);
}

// The packed, odd-length and symmetric walks must round the same products
// whether or not another observable keeps an extra accumulator live.
static void test_joint_rounding() {
    using namespace gravity;
    constexpr size_t n = 578;
    std::vector<double> x(3*n), w(n), h(n), p(n), a(3*n), phi(n), acc(3*n), tidal(9*n);
    std::vector<std::int64_t> rows(n);
    std::vector<Vec3> points(n);
    for (size_t i = 0; i < n; ++i) {
        rows[i] = static_cast<std::int64_t>(i);
        w[i] = 0.7 + std::sin(0.09*i)*0.4;
        h[i] = 0.03 + 0.002*(i%13);
        for (int j = 0; j < 3; ++j)
            points[i][j] = x[3*i+j] = std::sin(0.132*(i+1)*(j+2))+0.002*i;
    }
    const Vec3View xyz(x.data(),n);
    for (const auto law : {KernelKind::Plummer,KernelKind::CubicSplineW2}) {
        const Sources sources{xyz,w.data(),h.data(),law};
        const ParticleTargets targets{rows.data(),h.data()};
        direct_potentials_into(xyz,w.data(),h.data(),std::nullopt,law,p.data());
        direct_accelerations_into(xyz,w.data(),h.data(),std::nullopt,law,a.data());
        for (bool tensor : {false,true}) {
            direct_field(sources,xyz,targets,{phi.data(),acc.data(),tensor ? tidal.data() : nullptr});
            CHECK(p == phi);
            CHECK(a == acc);
        }
        const Vec3View probes(x.data()+2,n-1);
        direct_potentials_into(xyz,w.data(),h.data(),probes,law,p.data());
        direct_accelerations_into(xyz,w.data(),h.data(),probes,law,a.data());
        direct_field(sources,probes,{},{phi.data(),acc.data(),nullptr});
        CHECK(std::equal(p.begin(),p.end()-1,phi.begin()));
        CHECK(std::equal(a.begin(),a.end()-3,acc.begin()));
        for (int order : {0,3,5}) {
            auto tree = Octree::build(points,w.data(),6,order);
            tree.set_kernel(law);
            tree.set_softenings(h);
            compute_potentials_into(tree,0.61,p.data());
            compute_accelerations_into(tree,0.61,a.data());
            tree_field(tree,std::nullopt,0.61,phi.data(),acc.data());
            CHECK(p == phi);
            CHECK(a == acc);
        }
    }
}

int main() {
    test_joint_rounding();
    test_boundary_roundoff();
    test_mesh_curve();
    test_dual_tree();
    test_cartesian_translations();
    test_screened_kernel();
    test_opening_and_length_updates();
    test_softened_node_queries();
    test_vec3();
    test_common();
    test_kernel();
    test_moment();
    test_derivatives();
    test_eval();
    test_direct();
    test_direct_target_threads();
    test_direct_buffers();
    test_point_query_layouts<float>();
    test_point_query_layouts<double>();
    test_octree();
    test_octree_limits();
    test_softening_updates();
    test_traversal();
    test_traversal_buffers();
    test_particle_targets();
    test_translate_vs_direct();
    test_single_node_far_field();
    if (failures) { std::printf("%d FAILURE(S)\n", failures); return 1; }
    std::printf("ALL PASS\n");
    return 0;
}
