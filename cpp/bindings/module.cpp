#include <pybind11/pybind11.h>
#include <pybind11/numpy.h>
#include <pybind11/stl.h>

#ifdef _OPENMP
#include <omp.h>
#endif

#include <cstddef>
#include <cstdint>
#include <mutex>
#include <shared_mutex>
#include <optional>
#include <utility>
#include <stdexcept>
#include <string>
#include <vector>

#include "gravity/octree.hpp"
#include "gravity/direct.hpp"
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
    int previous;

    explicit ThreadOverride(std::size_t threads) : previous(threads ? omp_get_max_threads() : 0) {
        if (threads) omp_set_num_threads(static_cast<int>(threads));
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
    py::array_t<double> at_points(PyArr points, double theta, size_t threads) {
        const auto view = triples(points, "points");
        return evaluate<Acceleration>(view.size(), threads, [&](double* out) {
            std::shared_lock lock(mutex);
            if constexpr (Acceleration) accelerations_at_points_into(inner, view, theta, out);
            else potentials_at_points_into(inner, view, theta, out);
        });
    }
};

template<bool Acceleration>
static py::array_t<double> direct(PyArr& positions, PyArr* targets, OptionalArray& masses,
                                  size_t threads, OptionalArray& softenings, std::optional<uint8_t> kernel) {
    const auto pos = triples(positions, "positions");
    const auto mv = column(masses, "masses", pos.size());
    const auto sv = column(softenings, "softenings", pos.size());
    std::optional<Vec3View> tgt;
    if (targets) tgt = triples(*targets, "targets");
    const auto kind = parse_kernel_opt(kernel);
    if (softenings && !kind)
        throw py::value_error("softenings require an explicit kernel; pass kernel=0/1 (or omit softenings)");
    const auto n = tgt && pos.size() ? tgt->size() : pos.size();
    return evaluate<Acceleration>(n, threads, [&](double* out) {
        if constexpr (Acceleration) direct_accelerations_into(pos, mv, sv, tgt, kind, out);
        else direct_potentials_into(pos, mv, sv, tgt, kind, out);
    });
}

template<bool Acceleration>
static py::array_t<double> direct_self(PyArr positions, OptionalArray masses, size_t threads,
                                       OptionalArray softenings, std::optional<uint8_t> kernel) {
    return direct<Acceleration>(positions, nullptr, masses, threads, softenings, kernel);
}

template<bool Acceleration>
static py::array_t<double> direct_at_points(PyArr positions, PyArr targets, OptionalArray masses,
                                           size_t threads, OptionalArray softenings, std::optional<uint8_t> kernel) {
    return direct<Acceleration>(positions, &targets, masses, threads, softenings, kernel);
}

PYBIND11_MODULE(_native, m) {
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
        .def("compute_accelerations", &PyOctree::compute<true>, py::arg("theta"),
             py::arg("threads") = 0)
        .def("compute_potentials", &PyOctree::compute<false>, py::arg("theta"),
             py::arg("threads") = 0)
        .def("accelerations_at_points", &PyOctree::at_points<true>, py::arg("points"),
             py::arg("theta"), py::arg("threads") = 0)
        .def("potentials_at_points", &PyOctree::at_points<false>, py::arg("points"),
             py::arg("theta"), py::arg("threads") = 0);

    m.def("direct_accelerations_py", &direct_self<true>, py::arg("positions"),
          py::arg("masses") = py::none(), py::arg("threads") = 0, py::arg("softenings") = py::none(),
          py::arg("kernel") = py::none());
    m.def("direct_potentials_py", &direct_self<false>, py::arg("positions"),
          py::arg("masses") = py::none(), py::arg("threads") = 0, py::arg("softenings") = py::none(),
          py::arg("kernel") = py::none());
    m.def("direct_accelerations_at_points_py", &direct_at_points<true>,
          py::arg("positions"), py::arg("targets"), py::arg("masses") = py::none(),
          py::arg("threads") = 0, py::arg("softenings") = py::none(), py::arg("kernel") = py::none());
    m.def("direct_potentials_at_points_py", &direct_at_points<false>, py::arg("positions"),
          py::arg("targets"), py::arg("masses") = py::none(), py::arg("threads") = 0,
          py::arg("softenings") = py::none(), py::arg("kernel") = py::none());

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
