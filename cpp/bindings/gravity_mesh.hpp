#pragma once
// Included from module.cpp after the shared NumPy view and thread helpers.
#include "gravity/mesh.hpp"

static void register_gravity_mesh(py::module_& m) {
    using Dense = py::array_t<double, py::array::c_style>;
    m.def("gravity_deposit", [](PyArr points, OptionalArray masses, Dense grid, int order) {
        const auto x = triples(points, "points");
        const auto mass = column(masses, "mass", x.size());
        if (grid.ndim() != 3 || grid.shape(0) != grid.shape(1) || grid.shape(0) != grid.shape(2) ||
            !grid.writeable() || !grid.attr("flags").attr("aligned").cast<bool>())
            throw py::value_error("density must be a writable aligned cubic array");
        const auto overlap = py::module_::import("numpy").attr("may_share_memory");
        if (overlap(grid, points).cast<bool>() || (masses && overlap(grid, *masses).cast<bool>()))
            throw py::value_error("density must not share memory with sources");
        const MeshLayout layout{static_cast<size_t>(grid.shape(0)), order};
        auto* out = grid.mutable_data();
        py::gil_scoped_release release;
        deposit(layout, x, mass, out);
    }, py::arg("points"), py::arg("mass"), py::arg("density").noconvert(), py::arg("order"));

    m.def("gravity_sample", [](PyArr points, Dense grid, int order, bool autocorrelation, size_t threads,
                               int derivatives) {
        const auto x = triples(points, "points");
        if (grid.ndim() != 4 || grid.shape(0) < 1 || grid.shape(1) != grid.shape(2) ||
            grid.shape(1) != grid.shape(3) || !grid.attr("flags").attr("aligned").cast<bool>())
            throw py::value_error("fields must have shape (channels, n, n, n) and aligned storage");
        const MeshLayout layout{static_cast<size_t>(grid.shape(1)), order};
        const auto channels = static_cast<size_t>(grid.shape(0));
        const py::ssize_t width = derivatives == 2 ? 10 : derivatives == 1 ? 4 : grid.shape(0);
        py::array_t<double> values({points.shape(0), width});
        const auto* data = grid.data();
        auto* out = values.mutable_data();
        {
            py::gil_scoped_release release;
#ifdef _OPENMP
            ThreadOverride limit(threads);
#else
            (void)threads;
#endif
            sample(layout, x, data, channels, autocorrelation, out, derivatives);
        }
        return values;
    }, py::arg("points"), py::arg("fields").noconvert(), py::arg("order"),
       py::arg("autocorrelation"), py::arg("threads"), py::arg("derivatives") = 0);
}
