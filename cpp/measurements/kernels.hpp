#pragma once

#include <pybind11/pybind11.h>

namespace measurements {

void register_percentile(pybind11::module_& m);
void register_ellipsoid(pybind11::module_& m);
void register_grid_projection(pybind11::module_& m);
void register_volume(pybind11::module_& m);
void register_volume_ops(pybind11::module_& m);
void register_multiband(pybind11::module_& m);
void register_viz_arrays(pybind11::module_& m);
void register_observation(pybind11::module_& m);
void register_ray_percentiles(pybind11::module_& m);
void register_wide_camera(pybind11::module_& m);
void register_mesh_diagnostics(pybind11::module_& m);
void register_dtfe(pybind11::module_& m);
void register_interpolation(pybind11::module_& m);
void register_transfer(pybind11::module_& m);
void register_gradient_moments(pybind11::module_& m);
void register_stellar(pybind11::module_& m);
void register_voronoi(pybind11::module_& m);
void register_ppv(pybind11::module_& m);
void register_deposition(pybind11::module_& m);
void register_clumps(pybind11::module_& m);
void register_chunk_moments(pybind11::module_& m);
void register_kinematics(pybind11::module_& m);
void register_orbit_fields(pybind11::module_& m);
void register_phase_space(pybind11::module_& m);

}  // namespace measurements
