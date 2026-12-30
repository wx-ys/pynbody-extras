"""Detached torque measurements and mass-preserving spatial reductions."""

from typing import TYPE_CHECKING, Any

import numpy as np
from pynbody.array import SimArray

from pynbodyext.calculate.store.measurements import Measurement
from pynbodyext.kernels.intervals import SampleAxis
from pynbodyext.kernels.orbit_units import ACCELERATION, ENERGY
from pynbodyext.util.arrays import lengths_in_kpc
from pynbodyext.util.camera import orientation_basis

__all__ = ["TorqueResult"]

TORQUE = "Msol km^2 s^-2"


def _sum_xyz(vectors: np.ndarray) -> np.ndarray:
    """Put the particle axis last for pairwise summation of cancelling torques."""
    return np.ascontiguousarray(vectors.swapaxes(-1, -2)).sum(axis=-1)


def _edges(values: Any, *, radial: bool = False) -> SampleAxis:
    axis = SampleAxis(lengths_in_kpc(values))
    if radial and axis.edges[0] < 0:
        raise ValueError("Radial edges must be nonnegative.")
    return axis


def _errors(measured: np.ndarray, reference: np.ndarray, unit: str) -> Measurement:
    """Use the norm of the whole reference sample, retaining absolute errors at cancellation."""
    difference = np.linalg.norm(measured - reference, axis=-1)
    magnitude = np.linalg.norm(reference, axis=-1)
    scale = np.linalg.norm(magnitude)
    return Measurement(
        absolute=SimArray(difference, unit),
        rms=SimArray(np.linalg.norm(difference) / np.sqrt(len(difference)) if len(difference) else np.nan, unit),
        relative_rms=float(np.linalg.norm(difference) / scale) if scale else np.nan,
        relative=np.divide(difference, magnitude, out=np.full_like(difference, np.nan), where=magnitude > 0),
    )


class TorqueResult(Measurement):
    """Retain source-resolved forces and torques on an ordered target selection.

    Attributes
    ----------
    sources : tuple of str
        Ordered source labels. Each source has an independent leading axis.
    indices : ndarray
        Target rows in the active input selection.
    position, mass : SimArray
        Target levers (N, 3) in kpc and masses (N,) in Msol.
    center, axis : array-like
        Physical origin in kpc and unit direction for signed projections.
    acceleration, specific, torque : SimArray
        Arrays (S, N, 3) in (km/s)²/kpc, (km/s)² and Msol (km/s)².
    projected, specific_projected, total, total_projected : SimArray
        Signed axial torque and specific torque (S, N), vector sum (S, 3)
        and axial sum (S,).
    ids, velocity : array-like or None
        Exact target IDs and input velocities in km/s if tracking was requested.
    boundary, check_method, solver_info : str, str or None, dict
        Particle boundary, optional reference method and diagnostics by
        source. Earlier archives may omit these fields.
    potential_quality, in_sample_bounds : dict, optional
        Adaptive source decisions and Boolean target masks by source name.
        The sampled bounds give only a coarse coverage check.

    See Also
    --------
    GravitationalTorque : Measure a snapshot.
    angular_momentum_budget : Audit a sequence of tracked results.

    Notes
    -----
    Each row represents one instant. Totals include all selected targets.
    Adding overlapping source columns would count shared particles repeatedly.
    The arrays are independent of the original snapshot.

    Examples
    --------
    With a measured result named torques, sum inside two cylindrical rings.

    >>> from pynbodyext.properties import TorqueResult
    >>> assert isinstance(torques, TorqueResult)
    >>> rings = torques.profile([0, 2, 5])
    >>> assert rings.torque.shape == (len(torques.sources), 2, 3)
    """

    if TYPE_CHECKING:
        sources: tuple[str, ...]
        indices: np.ndarray
        position: SimArray
        mass: SimArray
        center: SimArray
        axis: np.ndarray
        acceleration: SimArray
        specific: SimArray
        torque: SimArray
        projected: SimArray
        specific_projected: SimArray
        total: SimArray
        total_projected: SimArray
        ids: np.ndarray | None
        velocity: SimArray | None
        boundary: str
        check_method: str | None
        solver_info: dict[str, dict[str, Any]]
        potential_quality: dict[str, dict[str, Any]]
        in_sample_bounds: dict[str, np.ndarray]

    def _reduce(self, cells: np.ndarray, keep: np.ndarray, shape: tuple[int, ...]) -> Measurement:
        size = int(np.prod(shape))
        selected = cells[keep]
        count = np.bincount(selected, minlength=size).reshape(shape)
        weights = np.asarray(self.mass.in_units("Msol"))[keep]
        mass = np.bincount(selected, weights=weights, minlength=size).astype(float, copy=False).reshape(shape)
        values = np.asarray(self.torque.in_units(TORQUE))
        torque = np.empty((len(self.sources), *shape, 3))
        for row, vectors in enumerate(values):
            for dim in range(3):
                summed = np.bincount(selected, weights=vectors[keep, dim], minlength=size)
                torque[row, ..., dim] = summed.reshape(shape)
        specific = np.divide(torque, mass[..., None], out=np.full_like(torque, np.nan), where=mass[..., None] > 0)
        return Measurement(
            sources=self.sources,
            count=count,
            mass=SimArray(mass, "Msol"),
            torque=SimArray(torque, TORQUE),
            specific=SimArray(specific, ENERGY),
            projected=SimArray(torque @ self.axis, TORQUE),
            specific_projected=SimArray(specific @ self.axis, ENERGY),
            axis=self.axis.copy(),
            center=self.center.copy(),
            excluded=int((~keep).sum()),
        )

    def profile(self, edges: Any, *, geometry: str = "cylindrical") -> Measurement:
        """Sum vector torques and compute mass-weighted specific torques in radial bins.

        Parameters
        ----------
        edges : array-like
            Increasing nonnegative edges in kpc. The last bin includes its upper edge.
        geometry : {"cylindrical", "spherical"}, optional
            Measure distances from the projection axis or from the origin.

        Returns
        -------
        Measurement
            Counts, mass, vectors (source, radius, xyz), signed projections and edges.
            Empty bins have zero torque and undefined specific torque.
        """
        radial = _edges(edges, radial=True)
        levers = np.asarray(self.position.in_units("kpc"))
        if geometry == "cylindrical":
            levers = np.cross(levers, self.axis)
        elif geometry != "spherical":
            raise ValueError("geometry must be cylindrical or spherical.")
        cells, keep = radial.assign(np.linalg.norm(levers, axis=1))
        result = self._reduce(cells, keep, (radial.nbins,))
        result.update(edges=SimArray(radial.edges.copy(), "kpc"), geometry=geometry)
        return result

    def map(self, x_edges: Any, y_edges: Any, *, north: Any = None) -> Measurement:
        """Project on the plane normal to the torque axis, with y along projected north.

        Parameters
        ----------
        x_edges, y_edges : array-like
            Increasing physical kpc edges. Include both outermost endpoints.
        north : array-like, optional
            A non-parallel direction. Default +y or +z near the y axis.

        Returns
        -------
        Measurement
            Count, mass, vectors (source, y, x, xyz), projections, sky axes and edges.
            Torque is integrated per pixel. Specific torque is the mass-weighted mean.
        """
        x, y = _edges(x_edges), _edges(y_edges)
        _, east, up = orientation_basis(self.axis, north)
        levers = np.asarray(self.position.in_units("kpc"))
        col, inside_x = x.assign(levers @ east)
        row, inside_y = y.assign(levers @ up)
        data = self._reduce(row * x.nbins + col, inside_x & inside_y, (y.nbins, x.nbins))
        data.update(
            x_edges=SimArray(x.edges.copy(), "kpc"), y_edges=SimArray(y.edges.copy(), "kpc"), x_axis=east, y_axis=up
        )
        return data

    def compare(self, reference: "TorqueResult") -> dict[str, Measurement]:
        """Compare acceleration and torque against a second solve on identical targets.

        Parameters
        ----------
        reference : TorqueResult
            Use the same source labels, target order, masses, levers and origin.

        Returns
        -------
        dict
            Per-source absolute, relative and RMS vector errors. Relative errors
            are NaN for a vanishing reference. No comparison of source membership
            can be inferred from a fitted field.
        """
        if not isinstance(reference, TorqueResult) or self.sources != reference.sources:
            raise ValueError("Use identical source labels in the same order.")
        for key in ("indices", "ids", "id_field"):
            if not np.array_equal(self[key], reference[key]):
                raise ValueError("Target rows and IDs must agree.")
        for key in ("position", "mass", "center"):
            if not np.array_equal(self[key], reference[key].in_units(self[key].units)):
                raise ValueError("Target masses, levers and origin must agree.")
        result = {name: Measurement() for name in self.sources}
        for key, unit in (("acceleration", ACCELERATION), ("torque", TORQUE)):
            values = np.asarray(self[key].in_units(unit))
            expected = np.asarray(reference[key].in_units(unit))
            for i, name in enumerate(self.sources):
                result[name][key] = _errors(values[i], expected[i], unit)
        return result
