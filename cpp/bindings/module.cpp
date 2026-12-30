#include <pybind11/pybind11.h>
#include <pybind11/numpy.h>
#include <pybind11/stl.h>

#ifdef _OPENMP
#include <omp.h>
#endif

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cmath>
#include <mutex>
#include <shared_mutex>
#include <optional>
#include <utility>
#include <stdexcept>
#include <string>
#include <vector>

#include "gravity/octree.hpp"
#include "gravity/direct.hpp"
#include "gravity/field.hpp"
#include "gravity/periodic.hpp"
#include "gravity/short_range.hpp"
#include "gravity/traversal.hpp"
#include "gravity/kernel.hpp"
#include "gravity/vec3.hpp"
#include "image/scatter.hpp"
#include "image/lic.hpp"
#include "image/isophotes.hpp"
#include "image/kinemetry.hpp"
#include "measurements/kernels.hpp"

namespace {

#ifdef _OPENMP
struct ThreadOverride {
    int previous = 0;

    explicit ThreadOverride(std::size_t threads) {
        if (!threads) return;
        // Explicit worker counts are ceilings. Cap before narrowing
        // size_t to the OpenMP int argument, including low-level callers.
        const int n = static_cast<int>(std::min<std::size_t>(threads, omp_get_num_procs()));
        const int active = omp_get_max_threads();
        if (n == active) return;
        previous = active;
        omp_set_num_threads(n);
    }
    ~ThreadOverride() {
        if (previous) omp_set_num_threads(previous);
    }
};
#endif

}  // namespace

namespace py = pybind11;
using namespace gravity;

// Keep a strong reference (including to any necessary conversion) until the
// numerical call has finished. Inputs may be read-only, reversed or broadcast.
using PyArr = py::array;
using OptionalArray = std::optional<PyArr>;

static void normalize(PyArr& a) {
    if (!py::array_t<double, 0>::check_(a) && !py::array_t<float, 0>::check_(a))
        a = py::array_t<double, py::array::forcecast>(a);
    if (!a.attr("flags").attr("aligned").cast<bool>())
        a = a.attr("copy")().cast<PyArr>();
}

static Vec3View triples(PyArr& a, const char* name) {
    if (a.ndim() != 2 || a.shape(1) != 3)
        throw py::value_error(std::string(name) + " must be an (N,3) array");
    normalize(a);
    const auto row = a.strides(0) / a.itemsize();
    const auto col = a.strides(1) / a.itemsize();
    const auto n = static_cast<size_t>(a.shape(0));
    if (a.itemsize() == sizeof(float)) return {static_cast<const float*>(a.data()), n, row, col};
    return {static_cast<const double*>(a.data()), n, row, col};
}

static ScalarView column(OptionalArray& a, const char* name, size_t n) {
    if (!a) return {};
    if (a->ndim() != 1 || static_cast<size_t>(a->shape(0)) != n)
        throw py::value_error(std::string(name) + " must be a length N vector");
    normalize(*a);
    const auto step = a->strides(0) / a->itemsize();
    if (a->itemsize() == sizeof(float)) return {static_cast<const float*>(a->data()), step};
    return {static_cast<const double*>(a->data()), step};
}

template<class T>
static const T* target_column(const OptionalArray& a, const char* name, size_t n) {
    if (!a) return nullptr;
    if (a->ndim() != 1 || static_cast<size_t>(a->shape(0)) != n ||
        !py::array_t<T, py::array::c_style>::check_(*a) || !a->attr("flags").attr("aligned").cast<bool>())
        throw py::value_error(std::string(name) + " requires a packed, aligned vector of target length");
    return static_cast<const T*>(a->data());
}

static ParticleTargets particle_targets(Vec3View sources, Vec3View targets, const OptionalArray& rows,
                                         const OptionalArray& lengths, double box = 0.0) {
    ParticleTargets data{target_column<std::int64_t>(rows, "source_indices", targets.size()),
                         target_column<double>(lengths, "target_softening", targets.size()), box};
    if (!std::isfinite(box) || box < 0) throw py::value_error("Invalid box_size");
    // Following the target octant excludes a source only if its coordinates match.
    if (rows || lengths) {
        for (size_t i = 0; i < targets.size(); ++i) {
            if (lengths && (!std::isfinite(data.softenings[i]) || data.softenings[i] < 0))
                throw py::value_error("target_softening must be finite and nonnegative");
            if (!rows || data.source_indices[i] == -1) continue;
            const auto j = static_cast<size_t>(data.source_indices[i]);
            if (data.source_indices[i] < 0 || j >= sources.size())
                throw py::value_error("source_indices must be -1 or valid source rows");
            const Vec3 p = sources[j], q = targets[i];
            if (p.x != q.x || p.y != q.y || p.z != q.z)
                throw py::value_error("source_indices must match target positions");
        }
    }
    return data;
}

// Cached trees keep an independent snapshot of the source particles.
static std::optional<std::vector<double>> owned_column(OptionalArray& a, const char* name, size_t n) {
    if (!a) return std::nullopt;
    const auto src = column(a, name, n);
    std::vector<double> result;
    result.reserve(n);
    for (size_t i = 0; i < n; ++i) result.push_back(src[i]);
    return result;
}

static std::optional<KernelKind> parse_kernel_opt(std::optional<uint8_t> kernel) {
    if (!kernel.has_value())
        return std::nullopt;
    switch (*kernel) {
        case 0: return KernelKind::Plummer;
        case 1: return KernelKind::CubicSplineW2;
        default: throw py::value_error("kernel must be 0 (Plummer) or 1 (CubicSplineW2)");
    }
}

static Octree owned_tree(PyArr& positions, OptionalArray& masses, size_t leaf_capacity,
                         uint8_t order, OptionalArray& softenings, std::optional<uint8_t> kernel) {
    const auto pos = triples(positions, "positions");
    auto mv = owned_column(masses, "masses", pos.size());
    auto sv = owned_column(softenings, "softenings", pos.size());
    std::vector<Vec3> xyz;
    xyz.reserve(pos.size());
    for (size_t i = 0; i < pos.size(); ++i) xyz.push_back(pos[i]);
    return Octree::from_owned(std::move(xyz), std::move(mv), std::move(sv), leaf_capacity, order,
                              parse_kernel_opt(kernel).value_or(KernelKind::Plummer));
}

// Allocate once under the GIL. No Python API calls inside the worker region.
template<bool Acceleration, class Compute>
static py::array_t<double> evaluate(size_t count, size_t threads, Compute compute) {
    const auto n = static_cast<py::ssize_t>(count);
    auto a = Acceleration ? py::array_t<double>({n, py::ssize_t{3}}) : py::array_t<double>(n);
    double* out = a.mutable_data();
    {
        py::gil_scoped_release release;
#ifdef _OPENMP
        ThreadOverride limit(threads);
#else
        (void)threads;
#endif
        compute(out);
    }
    return a;
}

struct PyOctree {
    Octree inner;
    std::shared_mutex mutex;

    PyOctree(PyArr positions, OptionalArray masses, size_t leaf_capacity,
             uint8_t multipole_order, OptionalArray softenings, std::optional<uint8_t> kernel)
        : inner(owned_tree(positions, masses, leaf_capacity, multipole_order, softenings, kernel)) {
        if (softenings && !kernel)
            throw py::value_error("softenings require an explicit kernel; pass kernel=0/1 (or omit softenings)");
        inner.build_mass_payload();
    }

    void build_mass(OptionalArray masses) {
        auto values = owned_column(masses, "masses", inner.positions.size());
        std::unique_lock lock(mutex);
        if (values) inner.set_masses(std::move(values));
        inner.build_mass_payload();
    }

    void set_softenings(OptionalArray softenings) {
        auto values = owned_column(softenings, "softenings", inner.positions.size());
        std::unique_lock lock(mutex);
        inner.set_softenings(std::move(values));
    }

    void set_kernel(std::optional<uint8_t> kernel) {
        std::unique_lock lock(mutex);
        inner.set_kernel(parse_kernel_opt(kernel).value_or(KernelKind::Plummer));
    }

    template<bool Acceleration>
    py::array_t<double> compute(double theta, size_t threads) {
        return evaluate<Acceleration>(inner.positions.size(), threads, [&](double* out) {
            // Release this lock before evaluate() reacquires the GIL.
            std::shared_lock lock(mutex);
            if constexpr (Acceleration) compute_accelerations_into(inner, theta, out);
            else compute_potentials_into(inner, theta, out);
        });
    }

    template<bool Acceleration>
    py::array_t<double> at_points(PyArr points, double theta, size_t threads, OptionalArray rows = {},
                                  OptionalArray lengths = {}) {
        const auto view = triples(points, "points");
        const auto data = particle_targets(inner.positions, view, rows, lengths);
        return evaluate<Acceleration>(view.size(), threads, [&](double* out) {
            std::shared_lock lock(mutex);
            if constexpr (Acceleration) accelerations_at_points_into(inner, view, theta, out, data);
            else potentials_at_points_into(inner, view, theta, out, data);
        });
    }
};

template<bool Acceleration>
static py::array_t<double> direct(PyArr& positions, PyArr* targets, OptionalArray& masses,
                                  size_t threads, OptionalArray& softenings, std::optional<uint8_t> kernel,
                                  OptionalArray rows = {}, OptionalArray lengths = {}, double box = 0.0) {
    const auto pos = triples(positions, "positions");
    const auto mv = column(masses, "masses", pos.size());
    const auto sv = column(softenings, "softenings", pos.size());
    std::optional<Vec3View> tgt;
    if (targets) tgt = triples(*targets, "targets");
    const auto kind = parse_kernel_opt(kernel);
    if ((softenings || lengths) && !kind)
        throw py::value_error("softenings require an explicit kernel; pass kernel=0/1 (or omit softenings)");
    const auto data = tgt ? particle_targets(pos, *tgt, rows, lengths, box) : ParticleTargets{};
    const auto n = tgt && pos.size() ? tgt->size() : pos.size();
    return evaluate<Acceleration>(n, threads, [&](double* out) {
        if constexpr (Acceleration) direct_accelerations_into(pos, mv, sv, tgt, kind, out, data);
        else direct_potentials_into(pos, mv, sv, tgt, kind, out, data);
    });
}

template<bool Acceleration>
static py::array_t<double> direct_self(PyArr positions, OptionalArray masses, size_t threads,
                                       OptionalArray softenings, std::optional<uint8_t> kernel) {
    return direct<Acceleration>(positions, nullptr, masses, threads, softenings, kernel);
}

template<bool Acceleration>
static py::array_t<double> direct_points(PyArr positions, PyArr targets, OptionalArray masses,
                                        size_t threads, OptionalArray h, std::optional<uint8_t> kernel,
                                        OptionalArray rows, OptionalArray lengths, double box) {
    return direct<Acceleration>(positions, &targets, masses, threads, h, kernel, rows, lengths, box);
}

template<class Compute>
static py::tuple evaluate_field(size_t count, size_t threads, bool tidal, Compute compute) {
    const auto n = static_cast<py::ssize_t>(count);
    constexpr py::ssize_t three = 3;
    py::array_t<double> phi(n), acc({n, three}), tensor({tidal ? n : 0, three, three});
    FieldOutput out{phi.mutable_data(), acc.mutable_data(), tidal ? tensor.mutable_data() : nullptr};
    {
        py::gil_scoped_release release;
#ifdef _OPENMP
        ThreadOverride limit(threads);
#else
        (void)threads;
#endif
        compute(out);
    }
    return py::make_tuple(phi, acc, tensor);
}

static Sources source_view(PyArr& pos, OptionalArray& masses, OptionalArray& lengths,
                           std::optional<uint8_t> kernel) {
    auto xyz = triples(pos, "positions");
    auto m = column(masses, "masses", xyz.size());
    auto h = column(lengths, "softenings", xyz.size());
    if (lengths && !kernel) throw py::value_error("softenings require an explicit kernel");
    if (h) h.check_lengths(xyz.size());
    return {xyz, m, h, parse_kernel_opt(kernel).value_or(KernelKind::Plummer)};
}

#include "gravity_mesh.hpp"
#include "gravity_walk.hpp"
#include "gravity_modes.hpp"

PYBIND11_MODULE(_native, m) {
    register_gravity_mesh(m);
    register_gravity_modes(m);
    m.doc() = "Native gravity, particle measurements and image scattering";
    m.attr("__version__") = "0.0.1";

    py::class_<PyOctree>(m, "Octree")
        .def(py::init<PyArr, std::optional<PyArr>, size_t, uint8_t, std::optional<PyArr>,
                      std::optional<uint8_t>>(),
             py::arg("positions"), py::arg("masses") = py::none(),
             py::arg("leaf_capacity") = 32, py::arg("multipole_order") = 0,
             py::arg("softenings") = py::none(), py::arg("kernel") = py::none())
        .def("build_mass", &PyOctree::build_mass, py::arg("masses") = py::none())
        .def("set_softenings", &PyOctree::set_softenings, py::arg("softenings") = py::none())
        .def("set_kernel", &PyOctree::set_kernel, py::arg("kernel") = py::none())
        .def("field", &paired_tree, py::arg("points"), py::arg("theta"), py::arg("threads") = 0,
             py::arg("source_indices") = py::none(), py::arg("target_softening") = py::none())
        .def("compute_accelerations", &PyOctree::compute<true>, py::arg("theta"),
             py::arg("threads") = 0)
        .def("compute_potentials", &PyOctree::compute<false>, py::arg("theta"),
             py::arg("threads") = 0)
        .def("accelerations_at_points", &PyOctree::at_points<true>, py::arg("points"),
             py::arg("theta"), py::arg("threads") = 0, py::arg("source_indices") = py::none(),
             py::arg("target_softening") = py::none())
        .def("potentials_at_points", &PyOctree::at_points<false>, py::arg("points"),
             py::arg("theta"), py::arg("threads") = 0, py::arg("source_indices") = py::none(),
             py::arg("target_softening") = py::none());

    m.def("direct_accelerations_py", &direct_self<true>, py::arg("positions"),
          py::arg("masses") = py::none(), py::arg("threads") = 0, py::arg("softenings") = py::none(),
          py::arg("kernel") = py::none());
    m.def("direct_potentials_py", &direct_self<false>, py::arg("positions"),
          py::arg("masses") = py::none(), py::arg("threads") = 0, py::arg("softenings") = py::none(),
          py::arg("kernel") = py::none());
    const auto bind_points = [&](const char* name, auto compute) {
        m.def(name, compute, py::arg("positions"), py::arg("targets"), py::arg("masses") = py::none(),
              py::arg("threads") = 0, py::arg("softenings") = py::none(), py::arg("kernel") = py::none(),
              py::arg("source_indices") = py::none(), py::arg("target_softening") = py::none(),
              py::arg("box_size") = 0.0);
    };
    bind_points("direct_accelerations_at_points_py", &direct_points<true>);
    bind_points("direct_potentials_at_points_py", &direct_points<false>);

    const auto particle_field = [](PyArr pos, OptionalArray masses, OptionalArray h,
                std::optional<uint8_t> kernel, PyArr points, OptionalArray rows, OptionalArray lengths,
                double box, size_t threads, bool tidal, double alpha, double cutoff, bool compensated) {
        auto sources = source_view(pos, masses, h, kernel);
        auto targets = triples(points, "points");
        auto meta = particle_targets(sources.positions, targets, rows, lengths, box);
        return evaluate_field(targets.size(), threads, tidal, [&](FieldOutput out) {
            if (alpha == 0) direct_field(sources, targets, meta, out, compensated);
            else ewald_real(sources, targets, meta, {box, alpha, cutoff}, out, compensated);
        });
    };
    m.def("walk_field",walk_field,py::arg("tree"),py::arg("points"),py::arg("rows"),py::arg("lengths"),
          py::arg("threads"),py::arg("tidal"),py::arg("theta"),py::arg("box"),py::arg("alpha"),
          py::arg("cutoff"),py::arg("taper"),py::arg("dual"),py::arg("self"),py::arg("rtol"),
          py::arg("atol"),py::arg("bounded"),py::arg("target_leaf_capacity")=0);
    m.def("particle_field", particle_field, py::arg("sources"),py::arg("masses"),py::arg("softenings"),
          py::arg("kernel"),py::arg("points"),py::arg("rows"),py::arg("lengths"),py::arg("box"),
          py::arg("threads"),py::arg("tidal"),py::arg("alpha"),py::arg("cutoff"),py::arg("compensated")=false);

    py::class_<CellList>(m, "GravityCells")
        .def(py::init([](PyArr points, double box, double cutoff, OptionalArray refinement) {
            const auto x = triples(points, "sources");
            const auto w = target_column<double>(refinement,"source_weights",x.size());
            py::gil_scoped_release release;
            return CellList(x,box,cutoff,w);
        }), py::arg("points"),py::arg("box"),py::arg("cutoff"),py::arg("source_weights")=py::none())
        .def_property_readonly("cells_per_axis", &CellList::cells_per_axis)
        .def("evaluate", [](const CellList& cells, PyArr pos, OptionalArray masses, OptionalArray h,
                std::optional<uint8_t> kernel, PyArr points, OptionalArray rows, OptionalArray lengths,
                double box, size_t threads, bool tidal, double alpha, double cutoff, OptionalArray refinement) {
            auto sources = source_view(pos,masses,h,kernel);
            auto targets = triples(points,"points");
            const auto w = target_column<double>(refinement,"target_weights",targets.size());
            auto meta = particle_targets(sources.positions,targets,rows,lengths,box);
            return evaluate_field(targets.size(),threads,tidal,[&](FieldOutput out) {
                cells.evaluate(sources,targets,meta,ShortRange{{box,alpha,cutoff}},out,w);
            });
        }, py::arg("sources"),py::arg("masses"),py::arg("softenings"),py::arg("kernel"),
           py::arg("points"),py::arg("rows"),py::arg("lengths"),py::arg("box"),py::arg("threads"),
           py::arg("tidal"),py::arg("alpha"),py::arg("cutoff"),py::arg("target_weights")=py::none());

    image::register_scatter(m);
    image::register_isophotes(m);
    image::register_kinemetry(m);
    lic::bind_steady(m);
    lic::bind_fast(m);
    lic::bind_unsteady(m);
    measurements::register_percentile(m);
    measurements::register_ellipsoid(m);
    measurements::register_grid_projection(m);
    measurements::register_volume(m);
    measurements::register_volume_ops(m);
    measurements::register_multiband(m);
    measurements::register_viz_arrays(m);
    measurements::register_observation(m);
    measurements::register_ray_percentiles(m);
    measurements::register_wide_camera(m);
    measurements::register_mesh_diagnostics(m);
    measurements::register_dtfe(m);
    measurements::register_interpolation(m);
    measurements::register_transfer(m);
    measurements::register_gradient_moments(m);
    measurements::register_stellar(m);
    measurements::register_voronoi(m);
    measurements::register_ppv(m);
    measurements::register_deposition(m);
    measurements::register_clumps(m);
    measurements::register_chunk_moments(m);
    measurements::register_kinematics(m);
    measurements::register_orbit_fields(m);
    measurements::register_phase_space(m);
}
