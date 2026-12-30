"""Sparse intrinsic and projected contributions and independent particle targets."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np
from pynbody import units
from pynbody.array import SimArray
from pynbody.snapshot import SimSnap
from scipy import sparse
from scipy.sparse.linalg import LinearOperator

from pynbodyext.analysis.orbits import figure_vectors
from pynbodyext.analysis.stellar import StellarComponents, StellarFeatures
from pynbodyext.calculate.store.measurements import Measurement
from pynbodyext.kernels.orbit_signals import deposit, pack, seeing, unpack
from pynbodyext.kernels.orbit_units import SPEED, TIME, physical, vectors
from pynbodyext.util.arrays import scalar_in_units, unit_label_for_storage

from .constraints import OrbitConstraint, raw_moments
from .diagnostics import OrbitComparison
from .maps import OrbitMaps, field_shape, maps, photometry, signal_unit
from .starts import population_tags, weight_vector
from .storage import OrbitStorage, iter_blocks, signature, store_blocks

if TYPE_CHECKING:
    from collections.abc import Iterator, Mapping
    from pathlib import Path

    from pynbodyext.products.orbit_blocks import Block

    from .library import OrbitLibrary


def _selected(mask: Any, shape: tuple[int, ...]) -> np.ndarray:
    if mask is None:
        return np.arange(np.prod(shape))
    a = np.asarray(mask)
    if np.ma.is_masked(mask) or a.shape != shape or a.dtype.kind != "b" or not a.any():
        raise ValueError("Supply a boolean mask of included data cells.")
    return np.flatnonzero(a)


def _measure(data: Any, unit: Any, shape: tuple[int, ...], rows: np.ndarray, name: str) -> np.ndarray:
    if np.shape(data) == shape:
        data = np.asanyarray(data).reshape(-1)[rows]
    elif np.shape(data) != (len(rows),):
        raise ValueError(f"{name} must match the map shape or selected rows.")
    return physical(data, unit, name)


def _particle_inputs(
    position: Any, velocity: Any, weight: Any, weighting: str, unit: str, ml: np.ndarray, need_velocity: bool
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    context: dict[str, float] = {}
    if isinstance(position, StellarComponents):
        position = position.features
    if isinstance(position, (SimSnap, StellarFeatures)):
        if velocity is not None:
            raise ValueError("Use velocities from the supplied measurement.")
        if isinstance(position, SimSnap):
            context.update(position.conversion_context())
            mass = position["mass"] if weight is None else None
            position, velocity = position["pos"], position["vel"] if need_velocity else None
            if any(not units.has_unit(value) for value in (position, velocity, mass) if value is not None):
                raise ValueError("Snapshot inputs require physical units.")
        else:
            position, velocity, mass = position.position, position.velocity, position.mass
        if weight is None:
            if weighting == "luminosity" and not np.all(ml == ml[0]):
                raise ValueError("Supply independent luminosities for particle targets with varying mass_to_light.")
            weight = physical(mass, "Msol", "mass", context) / ml[0]
    q = vectors(position, "kpc", "position", context)
    v = np.zeros_like(q) if velocity is None and not need_velocity else vectors(velocity, SPEED, "velocity", context)
    amount = physical(weight, unit, "weight", context)
    if not len(q) or q.ndim != 2 or v.shape != q.shape or amount.shape != (len(q),) or np.any(amount < 0):
        raise ValueError("Supply matching particles with one nonnegative weight per row.")
    return q, v, amount


class OrbitContributions(OrbitStorage, Measurement):
    """Linear observables per unit orbit mass, including finite-field losses.

    Attributes
    ----------
    fields, geometry : tuple and dict
        Extensive field names and the full intrinsic or detector definition.
    inside, outside, coverage, psf_loss : ndarray
        Geometric acceptance, complement, post-PSF acceptance and PSF
        edge loss per unit input. Failed columns have undefined coverage.
    velocity_loss : ndarray, optional
        Additional fraction outside the velocity histogram after seeing.
    valid, orbit_index, library_signature : ndarray and str
        Original admissible columns, order and upstream identity.
    weight_unit, mass_to_light : str and ndarray
        Numerical output unit and mass per unit light for luminosity data.

    Notes
    -----
    The flux field F integrates over a pixel or a cell. The histogram
    integrates over each velocity bin. No finite aperture normalization
    is applied. All spatial moments use inertial velocity components.

    Examples
    --------
    >>> from pynbodyext.analysis.schwarzschild import orbit_starts, build_library
    >>> from pynbodyext.properties import fit_potential
    >>> field = fit_potential([[1, 0, 0]], [1e9], nmax=0, lmax=0)
    >>> lib = build_library(field, orbit_starts([1, 0, 0], [0, 40, 0]), dt=0.1, steps=20)
    >>> from pynbodyext import viz
    >>> sky = lib.project(viz.Camera([0, 0, 0], [0, 0, 1], 4, 4, 8))
    >>> sky.matrix("F").shape
    (64, 1)
    """

    if TYPE_CHECKING:
        fields: tuple[str, ...]
        geometry: dict[str, Any]
        valid: np.ndarray
        weighting: str
        weight_unit: str
        mass_to_light: np.ndarray
        signature: str
        library_signature: str
        n_columns: int
        frame: dict[str, Any]
        coverage: np.ndarray
        family: np.ndarray

    def _rows(self, field: str) -> tuple[int, ...]:
        density = "brightness" if self.geometry["camera"] is not None else "density"
        if field not in (*self.fields, density):
            raise ValueError(f"{field!r} is not an available linear signal. Use {self.fields} or {density}.")
        return field_shape(field, self.geometry)

    def _columns(self, field: str) -> Iterator[tuple[slice, Any]]:
        size = int(np.prod(self._rows(field)))
        linear = field if field in self.fields else "F"
        keys = {linear, linear + "_indices", linear + "_indptr"}
        for rows, block in iter_blocks(self, keys):
            a = unpack(block, linear, (size, rows.stop - rows.start))
            if linear != field:
                a = a.multiply(1 / np.asarray(self.geometry["cell_size"]).reshape(-1, 1)).tocsc()
            yield rows, a

    def matrix(self, field: str = "F", *, stream: bool = False) -> Any:
        """Return a CSC matrix or a streaming LinearOperator with C-order rows."""
        if not stream:
            return sparse.hstack([a for _, a in self._columns(field)], format="csc")
        shape = (int(np.prod(self._rows(field))), self.n_columns)

        def forward(w: np.ndarray) -> np.ndarray:
            out = np.zeros(shape[0])
            for rows, a in self._columns(field):
                out += a @ w.ravel()[rows]
            return out

        def transpose(b: np.ndarray) -> np.ndarray:
            out = np.empty(shape[1])
            for rows, a in self._columns(field):
                out[rows] = a.T @ b.ravel()
            return out

        return LinearOperator(shape, matvec=forward, rmatvec=transpose, dtype=float)

    def predict(self, weights: Any, *, family: str | None = None) -> OrbitMaps:
        """Combine extensive quantities, then form velocities, dispersions and tag means."""
        w = weight_vector(weights, self.library_signature, self.valid)
        if family is not None:
            if family not in self.family:
                raise ValueError("No such family candidate in this library.")
            w = w * (self.family == family)
        signals = {key: np.zeros(int(np.prod(self._rows(key)))) for key in self.fields}
        for rows, block in iter_blocks(self):
            for key, y in signals.items():
                signals[key] += unpack(block, key, (len(y), rows.stop - rows.start)) @ w[rows]
        amount = w / self.mass_to_light
        budget = {key: float(amount[self.valid] @ self[key][self.valid]) for key in self["budgets"]}
        budget["total"] = float(amount.sum())
        result = maps(signals, self.geometry, self.weighting, self.weight_unit, self.frame, budget)
        result.update(source_signature=self.signature, family=family)
        return result

    def family_budget(self, weights: Any, *, mask: Any = None) -> OrbitComparison:
        """Account for the mass or light falling in selected cells after the PSF.

        The denominator here is the detected amount, including unresolved
        families. Compare with the global mass fractions of WeightFit.
        An empty aperture has undefined fractions.
        """
        w = weight_vector(weights, self.library_signature, self.valid)
        shape = self._rows("F")
        rows = _selected(mask, shape)
        selected = np.zeros(shape, dtype=bool)
        selected.flat[rows] = True
        if mask is None:
            amount = w * np.where(self.valid, self.coverage, 0.0) / self.mass_to_light
        else:
            amount = w * (self.matrix("F", stream=True).T @ selected.ravel().astype(float))
        detected = amount.sum()
        families = tuple(np.unique(self.family[self.valid]).tolist())
        by_family = np.array([amount[self.family == name].sum() for name in families])
        total = float(np.sum(w / self.mass_to_light))
        return OrbitComparison(
            families=families,
            amount=SimArray(by_family, self.weight_unit),
            weighting=self.weighting,
            fractions=by_family / detected if detected else np.full(len(families), np.nan),
            detected=SimArray(detected, self.weight_unit),
            total=SimArray(total, self.weight_unit),
            mask=selected,
            source_signature=self.signature,
            signature=signature(self.signature, w, selected),
        )

    def compare(self, other: OrbitContributions, *, field: str = "F") -> OrbitComparison:
        """Compare the same launches at two resolutions, seeds or integration lengths.

        Return total variation distances per column for F or losvd. Include
        the geometric, PSF and any channel losses as separate outcomes.
        A distance of one means disjoint support in these categories.
        Failed columns in either library have no distance.
        """
        if field not in ("F", "losvd") or field not in self.fields or field not in other.fields:
            raise ValueError("Compare common F or losvd contributions.")

        def identity(view: OrbitContributions) -> str:
            return signature(
                view["starts_signature"],
                view.geometry,
                view.frame,
                view.weighting,
                view.weight_unit,
                view.mass_to_light,
            )

        if identity(self) != identity(other):
            raise ValueError("Match starts, frame, detector and weighting before comparing occupations.")
        a, b = self._columns(field), other._columns(field)
        offset = end_a = end_b = 0
        delta = np.empty(self.n_columns)
        # Match column boundaries even when the disk chunk sizes differ.
        while offset < self.n_columns:
            if offset == end_a:
                rows_a, left = next(a)
                end_a = rows_a.stop
            if offset == end_b:
                rows_b, right = next(b)
                end_b = rows_b.stop
            end = min(end_a, end_b)
            diff = (
                left[:, offset - rows_a.start : end - rows_a.start]
                - right[:, offset - rows_b.start : end - rows_b.start]
            )
            delta[offset:end] = np.asarray(abs(diff).sum(axis=0)).ravel()
            offset = end
        delta *= self.mass_to_light
        for loss in ("outside", "psf_loss", "velocity_loss") if field == "losvd" else ("outside", "psf_loss"):
            delta += np.abs(self[loss] - other[loss])
        both = self.valid & other.valid
        return OrbitComparison(
            variation=np.where(both, delta / 2, np.nan),
            valid=both,
            changed_family=both & (self.family != other.family),
            field=field,
            sources=(self.signature, other.signature),
            signature=signature(self.signature, other.signature, field),
        )

    def observe(
        self,
        position: Any,
        velocity: Any = None,
        weight: Any = None,
        *,
        epoch: Any = None,
        tags: Mapping[str, Any] | None = None,
    ) -> OrbitMaps:
        """Measure an independent particle target on exactly the same detector.

        Pass a centred snapshot or stellar measurement, or matching
        positions, velocities and linear mass or luminosity values. If
        epoch in Myr is supplied, rotate the inertial coordinates into
        figure axes. Otherwise supply coordinates already in these axes.
        For a density or brightness alone use moments=False and supply
        just positions and weight, with no velocity edges.
        """
        needs_velocity = self.geometry["moments"] or self.geometry["velocity_edges"] is not None
        q, v, w = _particle_inputs(
            position, velocity, weight, self.weighting, self.weight_unit, self.mass_to_light, needs_velocity
        )
        if epoch is not None:
            time = np.asarray(scalar_in_units(epoch, TIME, "epoch"))
            q, v = (figure_vectors(a, time, self.frame["pattern_speed"], self.frame["phase"]) for a in (q, v))
        values = population_tags(tags, len(q), np.arange(len(q)))
        mix = seeing(self.geometry["psf"], self.geometry["shape"])
        matrix, losses = deposit(
            np.column_stack((q, v))[None], w, np.ones(1, dtype=bool), np.ones(1), values, self.geometry, mix
        )
        raw = {key: a.toarray().ravel() for key, a in matrix.items()}
        budget = {key: float(a[0]) for key, a in losses.items()}
        budget["total"] = float(w.sum())
        return maps(raw, self.geometry, self.weighting, self.weight_unit, self.frame, budget)

    def constraint(
        self,
        field: str,
        target: Any,
        *,
        error: Any = None,
        covariance: Any = None,
        hard: bool = False,
        mask: Any = None,
        name: str | None = None,
        stream: bool = False,
    ) -> OrbitConstraint:
        """Constrain an extensive field or a density using all cells or a True-for-included mask.

        A target OrbitMaps must have matching geometry and weighting.
        Scalars for error broadcast to the selected data. Supply covariance
        in selected row order. A streaming block avoids materializing the
        whole sparse matrix, at the cost of additional file passes.
        """
        shape = self._rows(field)
        if isinstance(target, OrbitMaps):
            target.check_alignment(self.geometry, self.weighting, self.frame)
            target = target[field]
        rows = _selected(mask, shape)
        unit = signal_unit(field, self.weight_unit)
        b = _measure(target, unit, shape, rows, "target")
        if error is not None:
            error = (
                physical(error, unit, "error") if np.ndim(error) == 0 else _measure(error, unit, shape, rows, "error")
            )
        if covariance is not None:
            covariance = physical(covariance, unit**2, "covariance")
        a = self.matrix(field, stream=stream)
        if mask is not None:
            if stream:
                select = sparse.csr_matrix(
                    (np.ones(len(rows)), (np.arange(len(rows)), rows)), shape=(len(rows), a.shape[0])
                )
                a = sparse.linalg.aslinearoperator(select) @ a
            else:
                a = a[rows]
        return OrbitConstraint(
            a,
            b,
            error,
            covariance,
            hard,
            name or field,
            self.library_signature,
            signature(self.signature, field, rows),
            self.valid,
            unit_label_for_storage(unit) or "1",
            shape,
            rows,
        )

    def kinematic_constraint(
        self,
        flux: Any,
        velocity: Any,
        dispersion: Any,
        covariance: Any,
        *,
        convention: str,
        mask: Any = None,
        name: str = "moments",
    ) -> OrbitConstraint:
        """Stack F, Fv and Fv² with the full propagated covariance of true moments.

        Use one field-major covariance for the included cells in numerical
        weight and km/s units. See raw_moments for the observation contract.
        """
        shape = self._rows("Fv")
        rows = _selected(mask, shape)
        f, v, s = (
            _measure(data, unit, shape, rows, name)
            for data, unit in ((flux, self.weight_unit), (velocity, SPEED), (dispersion, SPEED))
        )
        b, cov = raw_moments(f, v, s, covariance, convention=convention)
        matrix = sparse.vstack([self.matrix(field)[rows] for field in ("F", "Fv", "Fv2")])
        offset = np.arange(3)[:, None] * int(np.prod(shape))
        return OrbitConstraint(
            matrix,
            b,
            covariance=cov,
            name=name,
            library_signature=self.library_signature,
            source_signature=signature(self.signature, "moments", rows),
            valid=self.valid,
            unit="mixed",
            map_shape=(3, *shape),
            index=(rows + offset).ravel(),
        )

    def total(self, value: Any, *, error: Any = None, name: str | None = None) -> OrbitConstraint:
        """Constrain the full mass or luminosity including light outside the aperture."""
        unit = self.weight_unit
        b = scalar_in_units(value, unit, "total")
        if b < 0:
            raise ValueError("Total weight must be nonnegative.")
        err = None if error is None else scalar_in_units(error, unit, "error")
        return OrbitConstraint(
            (1 / self.mass_to_light)[None, :],
            [b],
            error=err,
            hard=error is None,
            name=name or "total_" + self.weighting,
            library_signature=self.library_signature,
            source_signature=self.signature,
            valid=self.valid,
            unit=unit,
        )


def contributions(
    library: OrbitLibrary, geometry: dict[str, Any], mass_to_light: Any, light_unit: str, path: str | Path | None
) -> OrbitContributions:
    """Accumulate in ordered column blocks without retaining or rebuilding the field."""
    if not isinstance(geometry["moments"], bool):
        raise ValueError("moments must be boolean.")
    n = library.n_columns
    weighting, unit, ml = photometry(n, mass_to_light, light_unit)
    mix = seeing(geometry["psf"], geometry["shape"])
    frame = {
        "axes": library.frame,
        "phase": library.integration["phase"],
        "pattern_speed": library.integration["pattern_speed"],
    }
    result = OrbitContributions(
        geometry=geometry,
        n_columns=n,
        mass_to_light=ml,
        weighting=weighting,
        weight_unit=unit,
        frame=frame,
        orbit_index=library.orbit_index,
        valid=library.valid,
        family=library.family,
        library_signature=library.signature,
        starts_signature=library["starts_signature"],
        signature=signature(library.signature, geometry, weighting, unit, ml),
    )

    def blocks() -> Iterator[Block]:
        size = 0
        for rows, block in iter_blocks(library, {"phase"}):
            tags = {key: np.asarray(value)[rows, None] for key, value in library.starts.tags.items()}
            tags = {key: np.broadcast_to(value, block["phase"].shape[:2]) for key, value in tags.items()}
            matrix, budgets = deposit(
                block["phase"], library.dwell, library.valid[rows], 1 / ml[rows], tags, geometry, mix
            )
            if rows.start == 0:
                result.update(fields=tuple(matrix), budgets=tuple(budgets), nnz=dict.fromkeys(matrix, 0))
                result.update({key: np.empty(n) for key in budgets})
            for key, values in budgets.items():
                result[key][rows] = values
            for key, a in matrix.items():
                result["nnz"][key] += a.nnz
            arrays = pack(matrix)
            size += sum(a.nbytes for a in arrays.values())
            yield rows, arrays
        result["matrix_bytes"] = size

    store_blocks(result, blocks(), path)
    return result
