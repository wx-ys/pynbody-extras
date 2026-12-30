# Find the tests for a change

[简体中文](README.zh-CN.md) · [Repository guide](../AGENTS.md) · [Package guide](../pynbodyext/AGENTS.md) · [Architecture](../docs/design/architecture.md)

Run pytest from the repository root in the development environment.
Start with the closest `test_<feature>.py` module. Pair a scientific example
with the contract for the boundary it crosses.

| Change | Focused tests |
| --- | --- |
| Snapshot I/O and gas fields | [Bounded reads](test_arepo.py), [native reads](test_arepo_snapshot.py), [dependencies and access order](test_snapshot_fields.py), [persistent forks](test_particle_cache_gadget.py) |
| Public imports and installation | [Package layers](test_package_layers_contract.py), [fresh imports](test_flat_packages.py), [distribution ownership](test_installation_contract.py) |
| Calculator node or recipe | [Graph contracts](test_calculate_contract.py), [signature round trip](test_signature_roundtrip.py), [transform scopes](test_pipeline_branch_scopes.py) |
| A profile or grid measurement | [Measurement composition](test_composable_measurements.py), [units](test_bin_scientific_units.py), [archived values](test_saved_bins.py) |
| Gravity | [Snapshot units](test_gravity_snapshot_field.py), [isolated models](test_gravity_continuum.py), [lattice reference](test_gravity_ewald.py), [mesh modes](test_gravity_mesh.py), [split kernels](test_gravity_split.py), [FMM](test_gravity_fmm.py), [analysis](test_gravity_analysis.py) |
| A physical quantity | [Inertia](test_inertia.py), [radial flux](test_radial_mass_flux.py), [galaxy populations](test_galaxy_populations.py) |
| Detection and uncertainties | [Calibration and refits](test_photometry_calibration.py), [covariance](test_photometry_covariance.py), [projected derivatives](test_photometry_derivatives.py), [stored experiments](test_photometry_workflow.py) |
| Photometric decomposition | [Laws](test_photometry_profiles.py), [pixels](test_photometry_render.py), [fits](test_photometry_fit.py), [contracts](test_photometry_contracts.py), [recovery](test_photometry_recovery.py), [replay](test_photometry_workflow.py) |
| Actions and stellar migration | [Fields](test_action_reference.py), [angles](test_action_angles.py), [fits](test_action_fit.py), [focal length](test_focal_scan.py), [guiding radii](test_guiding_centre.py), [histories](test_radial_migration.py), [force decisions](test_action_quality.py), [replay](test_action_workflow.py) |
| Adaptive potentials | [Selection](test_adaptive_potential.py), [analytic controls](test_adaptive_science.py), [spherical](test_expansion_statistics.py) and [grid](test_cylindrical_statistics.py) statistics, [orbits](test_orbit_fidelity.py) and [replay](test_adaptive_workflow.py) |
| Stellar kinematic decomposition | [Orbital features](test_stellar_features.py), [estimators](test_stellar_estimators.py), [evolution](test_stellar_history.py), [workflow and replay](test_stellar_workflow.py) |
| Stellar maps | [Measurements, alignment and recipes](test_stellar_maps.py), [overview and layout](test_stellar_overview.py) |
| Orbit superposition | [Launches](test_schwarzschild_starts.py), [residence time](test_schwarzschild_library.py), [PSF and moments](test_schwarzschild_signals.py), [weights](test_schwarzschild_fit.py), [analytic controls](test_schwarzschild_science.py), [convergence](test_schwarzschild_comparisons.py), [panels](test_schwarzschild_panels.py), [workflow](test_schwarzschild_workflow.py) |
| Tensor virial analysis | [Observers](test_tensor_virial.py), [force sources](test_virial_gravity.py), [time derivatives](test_virial_history.py), [gas boundaries](test_gas_virial.py), [runnable controls](test_virial_example.py) |
| Image or native acceleration | [Pixel order](test_plot_image_bins.py), [extension availability](test_native_availability.py), [native comparisons](../cpp/README.md) |
| Database, result versions and recovery | [SQL workflows](test_sql_workflows.py), [versions](test_result_versions.py), [recovery](test_database_member_recovery.py) |
| Trees, studies and time series | [SubLink](test_sublink.py), [main branch](test_branch_study.py), [redshift alignment](test_study_redshift.py) |
| Repository tools | [Guide navigation](test_package_guides.py), [work items](test_docs_work_items.py), [measurement benchmarks](test_measurement_benchmarks.py) |

[conftest.py](conftest.py) owns shared fixtures and data markers. See
[calculate_helpers.py](calculate_helpers.py) and [native_helpers.py](native_helpers.py)
for reusable test utilities. [import_graph.py](import_graph.py) runs independently.
[typing/bin_fields.py](typing/bin_fields.py) is checked by mypy.

```sh
python -m pytest -q tests/test_package_guides.py
python -m pytest -m "not data and not slow"
python -m pytest
```

The final command includes data-backed tests and can download about 1.1 GB on first use.
