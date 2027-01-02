"""Threshold hierarchies, oriented triangular surfaces and transport across them."""

from typing import Any

from pynbody.array import SimArray

from pynbodyext.calculate.nodes.base import CalculatorBase  # noqa: F401 - inherited source annotation
from pynbodyext.calculate.nodes.postprocessors import PostprocessorBase
from pynbodyext.calculate.nodes.sequences import freeze_axis
from pynbodyext.calculate.params.fields import Param, record_init_value  # noqa: F401 - inherited source annotation
from pynbodyext.kernels.surfaces import (
    freeze_grid_cut,
    grid_clumps,
    iso_surface,
    surface_mass_flux,
    surface_volume_flux,
)

__all__ = ["GridClumps", "IsoSurface", "SurfaceMassFlux", "SurfaceVolumeFlux"]


@PostprocessorBase.dataclass
class GridClumps(PostprocessorBase[dict[str, Any]]):
    """Find linked superlevel regions in a deposited three-dimensional field.

    Parameters
    ----------
    thresholds : array-like
        Strictly increasing inclusive cutoffs in field units.
    field : str, default "density"
        Scalar grid field used for grouping.
    min_cells : int, default 1
        Smallest retained component size.
    connectivity : {6, 18, 26}, default 6
        Link faces, also edges, or also corners.
    source : calculator
        Deposited scalar field on a three-dimensional Cartesian grid.

    Returns
    -------
    dict
        .run(sim).value contains labels per level, counts, volumes in cubic kpc,
        parent IDs and leaf flags. Labels have shape (levels, n0, n1, n2).
        grid_axes gives three axis names in storage order. grid_edges gives
        three kpc vectors of lengths n0 + 1, n1 + 1 and n2 + 1.

    See Also
    --------
    grid_clumps : Segment a detached field.

    Notes
    -----
    Label connected cells independently at each threshold. Group volumes can
    overlap across levels, so summing all levels double counts material.

    Examples
    --------
    Use two 1 Msol gas particles at (0.5, 0.5, 0.5) and (1.5, 0.5, 0.5) kpc.

    >>> import numpy as np
    >>> from pynbodyext.properties import GridClumps, ParticleDeposit
    >>> from pynbodyext.calculate import Bin1D
    >>> bins = Bin1D("x", edges=[0, 1, 2]) @ Bin1D("y", edges=[0, 1]) @ Bin1D("z", edges=[0, 1])
    >>> src = ParticleDeposit(bins, method="ngp")
    >>> groups = GridClumps([0.5], source=src)(gas)
    >>> np.testing.assert_array_equal(groups["count"], [2])
    """

    signature_name = "pynbodyext.properties.GridClumps"
    signature_version = 1
    thresholds: Any
    field: str = "density"
    min_cells: int = 1
    connectivity: int = 6

    def __post_init__(self) -> None:
        self.thresholds = freeze_grid_cut(self.thresholds)
        if isinstance(self.thresholds, tuple):
            # freeze_grid_cut already detached these read-only scalar arrays.
            record_init_value(self, "thresholds", self.thresholds)
        else:
            freeze_axis(self, "thresholds")

    def process(self, value: Any) -> dict[str, Any]:
        """Label connected cells reaching each threshold in the selected three-dimensional grid field."""
        return grid_clumps(
            value, self.thresholds, field=self.field, min_cells=self.min_cells, connectivity=self.connectivity
        )


@PostprocessorBase.dataclass
class IsoSurface(PostprocessorBase[dict[str, Any]]):
    """Extract a triangular surface from an upstream Cartesian grid.

    Parameters
    ----------
    level : scalar
        Isovalue in field units.
    field : str, default "density"
        Grid scalar from which to construct the surface.
    outward : {"decreasing", "increasing"}
        Orient normals toward lower (default) or higher field values.
    source : calculator
        Upstream three-dimensional Cartesian grid.

    Returns
    -------
    dict
        .run(sim).value contains vertices and centroids in kpc, triangular faces,
        oriented unit normals, face_area and total area in kpc².

    See Also
    --------
    iso_surface : Extract the mesh from a measured grid.

    Notes
    -----
    Interpolate linearly within tetrahedra between cell centres. The planar cut in
    the example spans only the inner 1 kpc by 1 kpc between sample centres, with
    no extrapolation to the box boundary.

    Examples
    --------
    Use box_bins with xyz edges [0, 1, 2] kpc per axis. The snapshot layer has one
    particle at each cell centre, 3 Msol at x = 0.5 and 1 Msol at x = 1.5 kpc. All
    velocities are 10 km/s along +x.

    >>> import numpy as np
    >>> from pynbodyext.properties import IsoSurface, ParticleDeposit
    >>> mass = ParticleDeposit(box_bins)
    >>> mesh = IsoSurface(2, source=mass)(layer)
    >>> np.testing.assert_allclose(mesh["area"].in_units("kpc^2"), 1)
    >>> np.testing.assert_allclose(mesh["centroids"][:, 0], 1)
    """

    signature_name = "pynbodyext.properties.IsoSurface"
    signature_version = 1
    level: Any
    field: str = "density"
    outward: str = "decreasing"

    def __post_init__(self) -> None:
        self.level = freeze_grid_cut(self.level)
        record_init_value(self, "level", self.level)

    def process(self, value: Any) -> dict[str, Any]:
        """Extract a triangular mesh at the selected field level and orient its face normals."""
        return iso_surface(value, self.level, field=self.field, outward=self.outward)


@PostprocessorBase.dataclass
class SurfaceMassFlux(PostprocessorBase[dict[str, SimArray]]):
    """Measure signed mass flux from a surface, velocity and mass density.

    Parameters
    ----------
    velocity_field : str, default "values"
        Grid key for xyz velocities in km/s.
    density_field : str, default "density"
        Grid key for mass density in Msol/kpc³.
    source : Pipeline
        Exactly three named outputs, surface, velocity and density.

    Returns
    -------
    dict
        .run(sim).value contains signed face flux, inflow, outflow and net totals
        in Msol/yr.

    See Also
    --------
    surface_mass_flux : Supply a detached mesh and velocity samples.

    Notes
    -----
    At each triangle centroid multiply area by the velocity component along the
    oriented normal, then by the required density. Reversing the normals changes
    the sign of the net flux.

    Examples
    --------
    Use box_bins with xyz edges [0, 1, 2] kpc per axis. The snapshot layer has one
    particle at each cell centre, 3 Msol at x = 0.5 and 1 Msol at x = 1.5 kpc. All
    velocities are 10 km/s along +x.

    >>> import numpy as np
    >>> from pynbodyext.properties import SurfaceMassFlux, ParticleDeposit, IsoSurface
    >>> from pynbodyext.calculate import Pipeline
    >>> mass = ParticleDeposit(box_bins)
    >>> mesh = IsoSurface(2, source=mass)
    >>> speed = ParticleDeposit(box_bins, "vel", weight_field="mass")
    >>> src = Pipeline({"surface": mesh, "velocity": speed, "density": mass})
    >>> out = SurfaceMassFlux(source=src)(layer)
    >>> np.testing.assert_allclose(out["net"].in_units("Msol km s^-1 kpc^-1"), 20)
    """

    required_inputs = ("surface", "velocity", "density")
    signature_name = "pynbodyext.properties.SurfaceMassFlux"
    signature_version = 1
    velocity_field: str = "values"
    density_field: str = "density"

    def process(self, value: Any) -> dict[str, SimArray]:
        """Weight the signed normal flow by the measured density."""
        return surface_mass_flux(
            value["surface"],
            value["velocity"],
            density=value["density"],
            velocity_field=self.velocity_field,
            density_field=self.density_field,
        )


@PostprocessorBase.dataclass
class SurfaceVolumeFlux(PostprocessorBase[dict[str, SimArray]]):
    """Measure signed volume flux through an oriented surface.

    Parameters
    ----------
    velocity_field : str, default "values"
        Grid key for xyz velocities in km/s.
    source : Pipeline
        Exactly two named outputs, surface and velocity.

    Returns
    -------
    dict
        .run(sim).value contains signed face flux, inflow, outflow and net totals
        in kpc³/yr.

    See Also
    --------
    surface_volume_flux : Integrate detached values.
    SurfaceMassFlux : Require a density and measure mass transport.

    Notes
    -----
    Multiply oriented area by normal velocity. Negative flux denotes inflow.

    Examples
    --------
    Use the same two-layer snapshot and grid as SurfaceMassFlux.

    >>> import numpy as np
    >>> from pynbodyext.properties import SurfaceVolumeFlux, ParticleDeposit, IsoSurface
    >>> from pynbodyext.calculate import Pipeline
    >>> mesh = IsoSurface(2, source=ParticleDeposit(box_bins))
    >>> speed = ParticleDeposit(box_bins, "vel", weight_field="mass")
    >>> src = Pipeline({"surface": mesh, "velocity": speed})
    >>> out = SurfaceVolumeFlux(source=src)(layer)
    >>> np.testing.assert_allclose(out["net"].in_units("km s^-1 kpc^2"), 10)
    """

    required_inputs = ("surface", "velocity")
    signature_name = "pynbodyext.properties.SurfaceVolumeFlux"
    signature_version = 1
    velocity_field: str = "values"

    def process(self, value: Any) -> dict[str, SimArray]:
        """Integrate normal flow over the supplied surface."""
        return surface_volume_flux(value["surface"], value["velocity"], velocity_field=self.velocity_field)
