"""Execute projected and spatial science examples on small physical inputs."""

import doctest
import inspect
import re

import numpy as np
import pynbody
import pytest
from pynbody.array import SimArray

from pynbodyext import properties as p
from pynbodyext.calculate import Bin1D

PROJECTED_MEASUREMENTS = (
    p.StellarPhotometry,
    p.isophote_shape,
    p.ProjectedKinematics,
    p.combine_kinematics,
    p.GasProjection,
    p.gas_projection_image,
    p.GasAperture,
    p.gas_aperture,
    p.observation_geometry,
    p.XRayObservation,
    p.absorption_path,
    p.survey_volume,
    p.xray_observation,
    p.lensing_geometry,
    p.LensingMap,
    p.LensingProfile,
    p.lensing_map,
    p.lensing_profile,
    p.XRayBands,
    p.apec_band_table,
    p.xray_band_table,
    p.xray_emissivity,
    p.SpectroscopicTemperature,
    p.ColumnDensity,
    p.CoveringFraction,
    p.Sightline,
    p.absorption_line,
    p.SightlineAbsorption,
    p.sightline_absorption,
    p.column_density_distribution,
    p.voigt_spectrum,
    p.PPVCube,
    p.ppv_spectrum,
    p.position_velocity,
    p.write_ppv,
    p.PositionVelocity,
    p.PPVSpectrum,
)

SPATIAL_FIELDS = (
    p.ParticleDeposit,
    p.GridSample,
    p.sample_grid,
    p.SPHSample,
    p.LeafGrid,
    p.leaf_deposit,
    p.leaf_sample,
    p.leaf_ray,
    p.leaf_gradient,
    p.GridRay,
    p.OffAxisProjection,
    p.ray_transfer,
    p.grid_ray,
    p.off_axis_projection,
    p.VoronoiMeasurement,
    p.Streamline,
    p.SPHStreamline,
    p.streamline,
    p.ImageClumps,
    p.segment_image,
    p.ParticleClumps,
    p.ClumpCatalogue,
    p.GridClumpCatalogue,
    p.grid_clump_catalogue,
    p.GridClumps,
    p.clump_tree,
    p.IsoSurface,
    p.SurfaceFlux,
    p.ClumpTree,
    p.grid_clumps,
    p.iso_surface,
    p.surface_flux,
    p.triangular_surface,
    p.SurfaceStatistics,
    p.SurfaceIntegral,
    p.SurfaceTransport,
    p.surface_integral,
    p.surface_statistics,
    p.surface_transport,
    p.velocity_spectrum,
    p.DensityVelocitySpectrum,
    p.density_velocity_spectrum,
)


@pytest.fixture
def inputs(tmp_path):
    gas = pynbody.new(gas=2)
    gas["pos"] = SimArray([[0.5, 0.5, 0.5], [1.5, 0.5, 0.5]], "kpc")
    gas["vel"] = SimArray([[0, 0, -10.0], [0, 0, 10.0]], "km s^-1")
    gas["mass"] = SimArray([1.0, 1.0], "Msol")
    for key, value, unit in (
        ("rho", 1, "Msol kpc^-3"),
        ("smooth", 0.4, "kpc"),
        ("ne", 1, "cm^-3"),
        ("nH", 1, "cm^-3"),
        ("temp", 1e7, "K"),
    ):
        gas[key] = SimArray([float(value)] * 2, unit)
    stars = pynbody.new(star=2)
    stars["pos"] = SimArray([[1.0, 0, 0], [-2.0, 0, 0]], "kpc")
    stars["mass"] = SimArray([2.0, 1.0], "Msol")
    stars["light"] = SimArray([2.0, 1.0], "W")
    sky = Bin1D("x", edges=[0, 1, 2]) @ Bin1D("y", edges=[0, 1])
    grid = {
        "axes": ("x", "y", "z"),
        "edges": ([0, 1, 2],) * 3,
        "values": SimArray(np.ones((2, 2, 2)), "K"),
        "density": SimArray(np.ones((2, 2, 2)), "Msol kpc^-3"),
        "velocity": SimArray(np.tile([1.0, 0.0, 0.0], (2, 2, 2, 1)), "km s^-1"),
    }
    layer = pynbody.new(gas=8)
    layer["pos"] = SimArray(np.indices((2, 2, 2)).reshape(3, -1).T + 0.5, "kpc")
    layer["mass"] = SimArray([3.0] * 4 + [1.0] * 4, "Msol")
    layer["vel"] = SimArray(np.tile([10.0, 0.0, 0.0], (8, 1)), "km s^-1")
    box_bins = Bin1D("x", edges=[0, 1, 2]) @ Bin1D("y", edges=[0, 1, 2]) @ Bin1D("z", edges=[0, 1, 2])
    return {
        "tmp_path": tmp_path,
        "gas": gas,
        "stars": stars,
        "sky": sky,
        "grid": grid,
        "layer": layer,
        "box_bins": box_bins,
    }


@pytest.mark.parametrize("entry", PROJECTED_MEASUREMENTS + SPATIAL_FIELDS, ids=lambda obj: obj.__name__)
def test_projection_reference_and_examples(entry, inputs):
    doc = inspect.cleandoc(entry.__doc__ or "")
    summary, *blocks = re.split(r"^([\w ]+)\n-+\n", doc, flags=re.MULTILINE)
    sections = dict(zip(blocks[::2], blocks[1::2], strict=True))
    assert summary.splitlines()[0].endswith(".")
    if entry is p.ClumpTree:
        assert {"Attributes", "Notes", "Examples", "See Also"} <= sections.keys()
        assert {"roots", "leaves"} <= set(re.findall(r"^(\w+) : ", sections["Attributes"], re.MULTILINE))
    else:
        assert {"Parameters", "Returns", "Notes", "See Also", "Examples"} <= sections.keys()
        entries = re.findall(r"^(\w+(?:, \w+)*) : .+\n    \S", sections["Parameters"], re.MULTILINE)
        assert {name for group in entries for name in group.split(", ")} == set(inspect.signature(entry).parameters)
    assert "from pynbodyext.properties import" in sections["Examples"]
    test = doctest.DocTestParser().get_doctest(doc, inputs, entry.__name__, inspect.getfile(entry), 0)
    assert any(example.want or "assert" in example.source for example in test.examples)
    result = doctest.DocTestRunner().run(test)
    assert result.failed == 0 and result.attempted == len(test.examples)
