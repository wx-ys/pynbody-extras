"""Boundary and range cases shared by the Python and native particle paths."""

import numpy as np
import pytest
from native_helpers import require_native
from pynbody.sph.kernels import CubicSplineKernel

from pynbodyext.calculate.bins._sph import scatter
from pynbodyext.calculate.bins._sph.geometry import SlabGrid
from pynbodyext.extensions.properties import particle_chunks as chunks


@pytest.mark.parametrize("dimensions", [2, 3])
def test_sph_table_boundary(monkeypatch, dimensions):
    require_native()
    from pynbodyext import _native

    kernel = CubicSplineKernel()
    if dimensions == 2:
        kernel = kernel.projection()
    a = np.ones(1)
    pos = np.zeros((1, dimensions))
    pos[0, :2] = np.sqrt(22 / 201)
    grid = SlabGrid(
        (1,) * dimensions,
        tuple(range(dimensions)),
        (np.zeros(1),) * dimensions,
        (-0.5,) * dimensions,
        (1.0,) * dimensions,
        (1,) * dimensions,
    )
    args = pos, a, 2 * a, a, a, grid, 0, 1, kernel, 1.0
    pairs = scatter.pairs_for_slab(*args)[2]
    monkeypatch.setattr(scatter, "native_pair_builder", lambda: None)
    expected = scatter.pairs_for_slab(*args)[2]
    np.testing.assert_array_equal(pairs, expected)
    if dimensions == 2:
        summed = _native.scatter_sums(
            pos,
            a,
            2 * a,
            [a],
            [a],
            scatter.kernel_table(kernel),
            2,
            1.0,
            grid.origins,
            grid.widths,
            [1, 1],
            grid.strides,
            0,
            1,
            1,
        )
        np.testing.assert_array_equal(summed[0], expected)


@pytest.mark.parametrize("native", [False, True])
@pytest.mark.parametrize("v,first_weight,mean,m2", [(1e200, 1.0, 1.0, 1e200), (1e100, 1e200, 1e-300, 1.0)])
def test_representable_weighted_moments_across_blocks(monkeypatch, native, v, first_weight, mean, m2):
    if native:
        require_native()
        assert chunks._native_moments() is not None
    else:
        monkeypatch.setattr(chunks, "_native_moments", lambda: None)
    data = {"x": np.zeros(2), "v": np.array([0.0, v]), "w": np.array([first_weight, 1e-200])}
    for size in (1, 2):
        parts = chunks.iter_particle_chunks(data, data.keys(), chunk_size=size)
        stats = chunks.chunked_profile(parts, {"x": [0, 1]}, ["v"], weight_field="w")["fields"]["v"]
        np.testing.assert_allclose(stats["m2"], [m2], rtol=1e-14, atol=0)
        np.testing.assert_allclose(stats["mean"], [mean], rtol=1e-14, atol=0)
        np.testing.assert_allclose(stats["variance"], [m2 / first_weight], rtol=1e-14, atol=0)
