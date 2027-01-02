"""Saved values and pure numerical kernels operate without particle hosts."""

import subprocess
import sys

import numpy as np
import pytest


def test_rectangular_minimum_image_preserves_half_period_ties_and_inputs():
    from pynbodyext.kernels.neighbourhood import minimum_image

    delta = np.array([[5., -4., 11.], [15., -12., -11.]])
    delta.flags.writeable = False
    period = np.array([10., 8., 6.])
    expected = [[5., -4., -1.], [-5., 4., 1.]]
    np.testing.assert_array_equal(minimum_image(delta, period), expected)
    np.testing.assert_array_equal(minimum_image(delta, 10.), minimum_image(delta, np.full(3, 10.)))
    assert minimum_image(delta, None) is delta
    for invalid in (np.ones(2), np.ones((2, 3)), [10, 8, 0], [10, np.nan, 6], np.ma.array(period, mask=True)):
        with pytest.raises(ValueError, match="box_size"):
            minimum_image(delta, invalid)


def test_numerical_kernels_have_no_calculator_or_extension_imports():
    subprocess.run(
        [
            sys.executable,
            "-c",
            """
import importlib, pkgutil, sys
from pynbodyext import kernels
for child in pkgutil.iter_modules(kernels.__path__, kernels.__name__ + "."):
    importlib.import_module(child.name)
forbidden = ("pynbodyext.calculate", "pynbodyext.extensions", "pynbodyext.properties", "pynbodyext.database")
loaded = {name for name in sys.modules if name.startswith(forbidden)}
assert not loaded, loaded
""",
        ],
        check=True,
    )


def test_detached_analysis_does_not_import_live_bin_measurements():
    subprocess.run(
        [
            sys.executable,
            "-c",
            """
import sys
from pynbodyext.extensions.profile_posts import bars, stellar
from pynbodyext.extensions.field_posts import coverage
from pynbodyext.extensions.posts import kinematics
from pynbodyext.extensions.postprocessors import bars as bar_calculator
forbidden = ("pynbodyext.calculate.bins._measurements", "pynbodyext.extensions.bin_derived")
loaded = {name for name in sys.modules if name.startswith(forbidden)}
assert not loaded, loaded
""",
        ],
        check=True,
    )


def test_grid_and_lensing_helpers_leave_calculator_imports_to_their_callers():
    subprocess.run(
        [
            sys.executable,
            "-c",
            """
import sys
from pynbodyext.properties import grid_clump_catalogue, leaf_ray, lensing_geometry, sample_grid, streamline
forbidden = ("pynbodyext.calculate", "pynbodyext.extensions.properties", "pynbodyext.extensions.postprocessors")
loaded = {name for name in sys.modules if name.startswith(forbidden)}
assert not loaded, loaded
""",
        ],
        check=True,
    )


def test_standalone_scientific_functions_come_from_the_kernel_layer():
    from pynbodyext import properties

    for name in (
        "ClumpTree",
        "grid_clump_catalogue",
        "grid_ray",
        "ray_transfer",
        "leaf_ray",
        "leaf_sample",
        "lensing_geometry",
        "lensing_profile",
        "streamline",
        "iso_surface",
        "surface_mass_flux",
        "surface_volume_flux",
    ):
        assert getattr(properties, name).__module__.startswith("pynbodyext.kernels."), name


def test_grid_sampling_and_deposition_share_the_adjoint_stencil():
    from pynbodyext.kernels.grids import _accumulate, _stencil, sample_grid

    edges = (np.array([0.0, 1.0, 3.0]),)
    points = np.array([[0.1], [1.1], [2.5]])
    values = np.array([1.0, -3.0, 7.0])
    target = np.array([4.0, 9.0])
    for periodic in (False, True):
        for method in ("ngp", "cic"):
            deposit, _ = _accumulate(values, _stencil(points, edges, method, periodic, batch=2), 2, None)
            sample = sample_grid({"edges": edges, "periodic": periodic, "values": target}, points, method=method)
            np.testing.assert_allclose(deposit @ target, values @ sample)


def test_species_field_uses_shared_capability_validation():
    from pynbodyext.extensions._shared.species import provides
    from pynbodyext.extensions.properties.species import GasSpecies

    source = GasSpecies(0.7)
    assert provides(source, "nH")
    assert not provides(source, "ne")
    assert source.field("nH").name == "nH"


def test_grouped_velocity_moments_keep_both_large_offsets_and_small_means():
    from pynbodyext.kernels.moments import grouped_velocity_moments

    bins = np.array([0, 0, 0, 1, 1, 1, 3, 4, 4])
    velocities = np.array([-1e16, 1e16, 1, 1e12 - 1, 1e12 + 1, -1e14, 1, 1e150, 1e150])
    weights = np.array([1, 1, 1, 0.3, 0.3, 0, 0, 1e200, 1e200])
    speeds, sigma = grouped_velocity_moments(velocities, bins, weights, 5)
    np.testing.assert_array_equal(speeds, [1 / 3, 1e12, np.nan, np.nan, 1e150])
    np.testing.assert_allclose(sigma, [np.sqrt(2 / 3) * 1e16, 1, np.nan, np.nan, 0])

def test_periodic_offset_retains_distinct_points_and_even_ties():
    from pynbodyext.kernels.neighbourhood import periodic_offset

    x = np.array([[-1.5, -0.5, 0.5], [1.5, 3.5, -6.5], [-10.0, 0.0, 1.0]])
    x.flags.writeable = False
    np.testing.assert_array_equal(periodic_offset(x, np.zeros(3), 1.0), x - np.rint(x))
    for c in [-1.0e-17, 1.0e-17]:
        actual = periodic_offset(x, np.full(3, c), 1.0)
        np.testing.assert_array_equal(actual[:2], np.copysign(0.5, c))
        np.testing.assert_array_equal(actual[2], -c)
        np.testing.assert_array_equal(periodic_offset(np.full(3, c), x, 1.0), -actual)
    p = np.array([[1.0, 0.0, 0.0]])
    np.testing.assert_allclose(periodic_offset(p, np.zeros(3), 0.1)[0, 0], -5.551115123125783e-17, atol=0)
    assert periodic_offset(np.empty((0, 3)), np.zeros(3), 1).shape == (0, 3)
    for bad in [np.ma.array(x, mask=True), x + 1j, [np.nan]]:
        with pytest.raises(ValueError, match="positions"):
            periodic_offset(bad, np.zeros(3), 1.0)
    with pytest.raises(ValueError, match="box_size"):
        periodic_offset(x, np.zeros(3), 0.0)


def test_grid_slices_keep_particle_order_and_bound_the_last_batch():
    from pynbodyext.kernels.grids import grid_slices

    assert list(grid_slices(0)) == []
    assert list(grid_slices(7, batch=3)) == [slice(0, 3), slice(3, 6), slice(6, 7)]
    with pytest.raises(ValueError, match="batch"):
        list(grid_slices(10, batch=0))


def test_real_fft_wavenumbers_preserve_rectangular_axes_and_nyquist_curvature():
    from pynbodyext.kernels.grids import real_fft_wavenumbers

    axes = ("z", "x", "y")
    shape = (6, 5, 8)
    widths = np.array([0.2, 0.5, 0.1])
    k, odd = real_fft_wavenumbers(shape, widths, axes)
    for output, axis in enumerate((1, 2, 0)):
        n = shape[axis]
        freq = np.fft.rfftfreq if axis == 2 else np.fft.fftfreq
        expected = 2 * np.pi * freq(n, d=widths[axis])
        assert k[output].shape == tuple(len(expected) if dim == axis else 1 for dim in range(3))
        np.testing.assert_array_equal(k[output].ravel(), expected)
        if n % 2 == 0:
            assert k[output].ravel()[n // 2] != 0
            expected[n // 2] = 0
        np.testing.assert_array_equal(odd[output].ravel(), expected)
    with pytest.raises(ValueError, match="permutation"):
        real_fft_wavenumbers(shape, widths, ("x", "x", "y"))
    with pytest.raises(ValueError, match="spacings"):
        real_fft_wavenumbers(shape, np.array([0.2, 0, 0.1]), axes)
