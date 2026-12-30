"""Endpoint accounting for a population of identified stars in two measured frames."""

from typing import TYPE_CHECKING, Any

import numpy as np
from pynbody.array import SimArray

from pynbodyext.analysis.histories.stellar_timeline import stellar_pairs
from pynbodyext.analysis.stellar_features import formation_boundary
from pynbodyext.calculate.store.measurements import Measurement
from pynbodyext.kernels.intervals import SampleAxis
from pynbodyext.kernels.orbit_units import MOMENTUM, physical
from pynbodyext.util.arrays import integer_ids, match_ids

_COLUMNS = ("radius", "guiding_radius", "offset", "lz", "jr", "jz")
_REFERENCES = ("fixed", "tilted", "epoch")
_EFFECTS = {"axis_effect": ("tilted", "fixed"), "potential_effect": ("epoch", "tilted")}
_WEIGHTS = ("count", "mass_before", "mass_after")


def _select(ids: np.ndarray, query: Any) -> np.ndarray:
    if query is None:
        return np.ones(len(ids), dtype=bool)
    integer_ids(query, "cohort", unique=True)
    keep = np.zeros(len(ids), dtype=bool)
    keep[match_ids(ids, query)[0]] = True
    return keep


def _weight(left: np.ndarray, right: np.ndarray, weight: str) -> np.ndarray:
    if weight not in _WEIGHTS:
        raise ValueError(f"Use one of {_WEIGHTS} for weight.")
    if weight == "count":
        return np.ones(len(left))
    return left if weight == "mass_before" else right


def _totals(mask: np.ndarray, left: np.ndarray, right: np.ndarray) -> Measurement:
    return Measurement(
        count=int(mask.sum()),
        mass_before=SimArray(left[mask].sum(), "Msol"),
        mass_after=SimArray(right[mask].sum(), "Msol"),
    )


class MigrationMatrix(Measurement):
    """A radial transition table with early rows, late columns and separate exclusions.

    Attributes
    ----------
    count, mass_before, mass_after : arrays
        Square tables of matched stars and their two endpoint masses in Msol.
    outside, invalid : Measurement
        Matched rows outside the chosen edges, or without a physical value at
        one or both ends. Each record has a count and both mass sums.
    edges : SimArray
        Common increasing edges in kpc, including the final upper edge.

    See Also
    --------
    MigrationInterval : Select the stellar cohort and the coordinate to bin.

    Notes
    -----
    These are extensive budgets. Conditional probabilities use only in-range
    matched stars. Check invalid, outside and the interval's missing IDs.

    Examples
    --------
    Given a measured migration interval step,

    >>> table = step.matrix()
    >>> assert table.probability().shape == table.count.shape
    """

    if TYPE_CHECKING:
        count: np.ndarray
        mass_before: SimArray
        mass_after: SimArray

    def probability(self, weight: str = "count") -> np.ndarray:
        """Normalize each initial bin by count, mass_before or mass_after, leaving empty rows NaN."""
        if weight not in _WEIGHTS:
            raise ValueError(f"Use one of {_WEIGHTS} for weight.")
        m = np.asarray(self[weight], float)
        total = m.sum(axis=1, keepdims=True)
        return np.divide(m, total, out=np.full_like(m, np.nan), where=total > 0)


class MigrationInterval(Measurement):
    """An exact-ID comparison of two stellar samples, with both endpoint masses.

    Attributes
    ----------
    shared_ids, missing_ids, entered_ids, birth_ids : ndarray
        Shared, absent, first observed without interval birth evidence, or
        independently dated new stars. Shared rows follow the later sample.
    mass_before, mass_after : SimArray
        Mass per shared ID in Msol. Remaining endpoint mass is recorded
        separately as missing_mass, entered_mass and birth_mass.
    continuous : ndarray
        Presence at every intervening observed sample without a cadence gap.
    axis_tilt, comparable : float, bool
        Directed tilt in degrees and permission to compare the two local planes.

    See Also
    --------
    RadialMigration : Select two epochs on a measured timeline.
    MigrationMatrix : Examine radial transitions and exclusions.

    Notes
    -----
    For any coordinate, delta in the epoch reference equals the fixed delta
    plus the axis and potential effects on their common valid support.
    This finite-difference convention does not determine a cause.

    Examples
    --------
    Given a history h with consecutive measured frames,

    >>> step = h.intervals[0]
    >>> assert len(step.delta("lz")) == len(step.shared_ids)
    """

    if TYPE_CHECKING:
        shared_ids: np.ndarray
        mass_before: SimArray
        mass_after: SimArray
        comparable: bool
        continuous: np.ndarray

    def _endpoints(self, name: str, reference: str) -> tuple[np.ndarray, np.ndarray]:
        if name not in _COLUMNS or reference not in _REFERENCES:
            raise ValueError(f"Choose a coordinate in {_COLUMNS} and a reference in {_REFERENCES}.")
        if reference != "fixed" and not self.comparable:
            return np.full(len(self.shared_ids), np.nan), np.full(len(self.shared_ids), np.nan)
        a, b = self["before"][reference], self["after"][reference]
        return np.asarray(a[name])[self["i"]], np.asarray(b[name])[self["j"]]

    def delta(self, name: str, reference: str = "fixed") -> SimArray:
        """Return the signed change or a controlled difference of changes.

        Parameters
        ----------
        name : {"radius", "guiding_radius", "offset", "lz", "jr", "jz"}
            Physical quantity to compare.
        reference : {"fixed", "tilted", "epoch", "axis_effect", "potential_effect"}
            The tilted comparison uses the fixed potential with the local
            pole. Axis effect is tilted minus fixed, potential effect is
            epoch minus tilted.

        Returns
        -------
        SimArray
            Late minus early per shared ID in kpc or kpc km/s. Missing
            support and disallowed plane comparisons give NaN.
        """
        if reference in _EFFECTS:
            a_ref, b_ref = _EFFECTS[reference]
            return self.delta(name, a_ref) - self.delta(name, b_ref)
        a, b = self._endpoints(name, reference)
        return SimArray(b - a, MOMENTUM if name in ("lz", "jr", "jz") else "kpc")

    def field_support(self, name: str = "guiding_radius", reference: str = "fixed") -> np.ndarray:
        """Select matched rows with force-budget evidence at both endpoints.

        Parameters
        ----------
        name : {"guiding_radius", "offset", "jr", "jz"}
            Check the complete guiding circle or estimated turning range in
            addition to the observed point. Radius and Lz need no fitted force.
        reference : {"fixed", "tilted", "epoch", "axis_effect", "potential_effect"}
            A difference of changes requires both comparisons to pass.

        Returns
        -------
        ndarray
            Boolean mask in shared_ids order. Require finite measurements,
            comparable axes where applicable and passed adaptive fits covering
            both endpoints. Absent or projected decisions cannot pass this
            screen. Geometric coverage alone gives no local error bound.

        Examples
        --------
        Given a measured interval step with adaptive references,

        >>> keep = step.field_support()
        >>> table = step.matrix(ids=step.shared_ids[keep])
        >>> assert table.matched.count == keep.sum()
        """
        if name not in ("guiding_radius", "offset", "jr", "jz"):
            raise ValueError("Choose a field-dependent coordinate from guiding_radius, offset, jr and jz.")
        if reference in _EFFECTS:
            a_ref, b_ref = _EFFECTS[reference]
            return self.field_support(name, a_ref) & self.field_support(name, b_ref)
        left, right = self._endpoints(name, reference)
        keep = np.isfinite(left) & np.isfinite(right)
        limit = "turning_in_sample_bounds" if name in ("jr", "jz") else "guiding_in_sample_bounds"
        for end, rows in (("before", "i"), ("after", "j")):
            data = self[end][reference]
            if data is None or "potential_quality" not in data or not data["potential_quality"]["passed"]:
                return np.zeros_like(keep)
            keep &= (data["in_sample_bounds"] & data[limit])[self[rows]]
        return keep

    def matrix(
        self, coordinate: str = "guiding_radius", *, reference: str = "fixed", ids: Any = None, edges: Any = None
    ) -> MigrationMatrix:
        """Bin a cohort by its two radii with separate invalid and overflow budgets.

        Parameters
        ----------
        coordinate : {"guiding_radius", "radius"}
            The circular reference or the instantaneous cylindrical distance.
        reference : {"fixed", "tilted", "epoch"}
            Field and pole convention.
        ids : array-like, optional
            Unique integer keys of a cohort. Default includes all shared stars.
        edges : array-like, optional
            Increasing nonnegative kpc boundaries. Default uses the history grid.

        Returns
        -------
        MigrationMatrix
            Count and mass tables in common bins with a closed last endpoint.
        """
        if coordinate not in ("guiding_radius", "radius"):
            raise ValueError("Choose guiding_radius or radius.")
        axis = radial_axis(self["edges"] if edges is None else edges)
        a, b = self._endpoints(coordinate, reference)
        selected = _select(self.shared_ids, ids)
        x, ok_x = axis.assign(a)
        y, ok_y = axis.assign(b)
        valid = selected & np.isfinite(a) & np.isfinite(b)
        use = valid & ok_x & ok_y
        size = axis.nbins
        key = x[use] * size + y[use]
        left, right = np.asarray(self.mass_before), np.asarray(self.mass_after)

        def table(weights: np.ndarray | None) -> np.ndarray:
            return np.bincount(key, weights, minlength=size**2).reshape(size, size)

        return MigrationMatrix(
            coordinate=coordinate,
            reference=reference,
            edges=SimArray(axis.edges.copy(), "kpc"),
            count=table(None),
            mass_before=SimArray(table(left[use]).astype(float), "Msol"),
            mass_after=SimArray(table(right[use]).astype(float), "Msol"),
            invalid=_totals(selected & ~valid, left, right),
            outside=_totals(valid & ~use, left, right),
            matched=_totals(selected, left, right),
        )

    def budget(self, *, reference: str = "fixed", ids: Any = None, weight: str = "mass_before") -> Measurement:
        """Summarize each signed change on its own measured support.

        Parameters
        ----------
        reference : str, default "fixed"
            Any delta convention, including axis_effect or potential_effect.
        ids : array-like, optional
            Unique integer keys. Default uses all matched stars.
        weight : {"mass_before", "mass_after", "count"}
            Weights for mean, RMS and population standard deviation.

        Returns
        -------
        Measurement
            Per coordinate, the count, both endpoint masses, effective
            sample size and weighted moments. Zero total weight yields NaN.
            The joint entry uses common support for all six quantities.
        """
        selected = _select(self.shared_ids, ids)
        left, right = np.asarray(self.mass_before), np.asarray(self.mass_after)
        w = _weight(left, right, weight)
        joint = selected.copy()
        result = Measurement(reference=reference, weight=weight, matched=_totals(selected, left, right))
        for name in _COLUMNS:
            change = self.delta(name, reference)
            x = np.asarray(change)
            use = selected & np.isfinite(x)
            joint &= use
            info = _totals(use, left, right)
            info["mean"] = info["rms"] = info["std"] = SimArray(np.nan, change.units)
            info["effective_count"] = 0.0
            if w[use].sum() > 0:
                fraction = w[use] / w[use].sum()
                mean = np.dot(fraction, x[use])
                info.update(
                    mean=SimArray(mean, change.units),
                    rms=SimArray(np.sqrt(np.dot(fraction, x[use] ** 2)), change.units),
                    std=SimArray(np.sqrt(np.dot(fraction, (x[use] - mean) ** 2)), change.units),
                    effective_count=float(1 / np.dot(fraction, fraction)),
                )
            result[name] = info
        result["joint"] = _totals(joint, left, right)
        return result

    def contributions(
        self, name: str = "radius", *, reference: str = "epoch", ids: Any = None, weight: str = "mass_before"
    ) -> Measurement:
        """Separate changes and their cross terms on exactly the same stars.

        Parameters
        ----------
        name : str, default "radius"
            A coordinate accepted by delta.
        reference : {"epoch", "fixed"}
            Split the change in the evolving or the common reference.
        ids : array-like, optional
            Unique stellar keys of a fixed cohort.
        weight : {"mass_before", "mass_after", "count"}
            Use the same nonnegative weights for every term.

        Returns
        -------
        Measurement
            Term labels, common valid mask, two endpoint masses, weighted
            means, raw second moments and population covariance. The sum
            of every matrix element, including both off-diagonal halves,
            yields the total mean square or variance on this support.

        Notes
        -----
        For radius, decompose the change in guiding radius and add
        the change in offset in the requested reference. In the epoch
        reference, split a quantity into the fixed change and changes
        caused by substituting the pole, then the field. A change of
        field can move the guiding radius and offset in opposite directions.
        Neither term is independently an estimate of a physical torque.
        """
        if reference not in ("epoch", "fixed"):
            raise ValueError("Use the epoch or fixed reference for contributions.")
        total = self.delta(name, reference)
        quantity = "guiding_radius" if name == "radius" else name
        terms = {f"{quantity}_fixed": self.delta(quantity)}
        if reference == "epoch":
            for effect in ("axis_effect", "potential_effect"):
                terms[f"{quantity}_{effect}"] = self.delta(quantity, effect)
        if name == "radius":
            terms[f"offset_{reference}"] = self.delta("offset", reference)
        x = np.column_stack([np.asarray(t) for t in terms.values()])
        left, right = np.asarray(self.mass_before), np.asarray(self.mass_after)
        weights = _weight(left, right, weight)
        selected = _select(self.shared_ids, ids)
        use = selected & np.isfinite(x).all(1) & np.isfinite(total)
        w = weights[use]
        z = x[use]
        y = np.asarray(total)[use]
        mean = np.full(len(terms), np.nan)
        second = covariance = np.full((len(terms), len(terms)), np.nan)
        effective = 0.0
        average = rms = std = np.nan
        if w.sum() > 0:
            w = w / w.sum()
            effective = float(1 / np.dot(w, w))
            mean = w @ z
            second = (z.T * w) @ z
            covariance = ((z - mean).T * w) @ (z - mean)
            average = w @ y
            rms = np.sqrt(w @ (y * y))
            std = np.sqrt(w @ (y - average) ** 2)
        unit = total.units
        return Measurement(
            coordinate=name,
            reference=reference,
            weight=weight,
            terms=tuple(terms),
            valid=np.asarray(use),
            matched=_totals(selected, left, right),
            support=_totals(use, left, right),
            effective_count=effective,
            mean=SimArray(mean, unit),
            second_moment=SimArray(second, unit**2),
            covariance=SimArray(covariance, unit**2),
            total_mean=SimArray(average, unit),
            total_rms=SimArray(rms, unit),
            total_std=SimArray(std, unit),
        )

    def exchange(self, *, reference: str = "fixed", ids: Any = None) -> Measurement:
        """Close the extensive angular momentum budget of a selected cohort.

        Parameters
        ----------
        reference : {"fixed", "tilted", "epoch"}
            Pole convention. Local comparisons require a permitted tilt.
        ids : array-like, optional
            Unique stellar keys, including any entrants and losses of interest.

        Returns
        -------
        Measurement
            Total Lz before and after, initial-mass weighted specific change,
            final-Lz weighted mass change, and signed entry, birth and loss
            terms in Msol kpc km/s. Residual is the closure error.
        """
        if reference not in _REFERENCES or (reference != "fixed" and not self.comparable):
            raise ValueError("Require a supported and comparable reference.")
        a, b = self["before"], self["after"]
        left, right = _select(a["ids"], ids), _select(b["ids"], ids)
        i, j = self["i"], self["j"]
        selected = left[i]
        j, i = j[selected], i[selected]
        m, w = np.asarray(a["mass"]), np.asarray(b["mass"])
        x, y = np.asarray(a[reference]["lz"]), np.asarray(b[reference]["lz"])
        before = np.dot(m[left], x[left])
        after = np.dot(w[right], y[right])
        carried = np.dot(m[i], y[j] - x[i])
        changed = np.dot(w[j] - m[i], y[j])
        added = right & self["entered"]
        born = right & self["newborn"]
        lost = left & self["missing"]
        entry = np.dot(w[added], y[added])
        birth = np.dot(w[born], y[born])
        loss = -np.dot(m[lost], x[lost])
        terms = {
            "before": before,
            "after": after,
            "carried": carried,
            "mass_change": changed,
            "entry": entry,
            "birth": birth,
            "loss": loss,
            "residual": after - before - carried - changed - entry - birth - loss,
        }
        return Measurement(**{k: SimArray(v, "Msol kpc km s^-1") for k, v in terms.items()})


def radial_axis(edges: Any) -> SampleAxis:
    """Use closed final intervals on positive physical radius grids."""
    axis = SampleAxis(physical(edges, "kpc", "edges"))
    if axis.edges[0] < 0:
        raise ValueError("Radial boundaries must be nonnegative.")
    return axis


def compare(
    left: dict[str, Any],
    right: dict[str, Any],
    intervening: tuple[dict[str, Any] | None, ...],
    gap: bool,
    edges: SimArray,
    max_tilt: float,
) -> MigrationInterval:
    """Separate the two endpoint selections before any cut on orbital validity."""
    born = None
    if right["formation"] is not None:
        scale = right["formation_kind"] == "scale_factor"
        lower = left["scale_factor"] if scale else left["time_gyr"]
        birth = np.asarray(right["formation"].in_units("1" if scale else "Gyr"))
        born = birth > formation_boundary(right, lower)
    i, j, missing, entered, newborn = stellar_pairs(left, right, born)
    shared = right["ids"][j]
    continuous = np.full(len(i), not gap)
    if not gap:
        for frame in intervening:
            assert frame is not None
            continuous &= _select(shared, frame["ids"])
    x, y = left["axis"], right["axis"]
    angle = float(np.degrees(np.arctan2(np.linalg.norm(np.cross(x, y)), x @ y)))
    old, new = left["mass"], right["mass"]
    return MigrationInterval(
        before=left,
        after=right,
        i=i,
        j=j,
        shared_ids=shared,
        edges=edges,
        continuous=continuous,
        missing=missing,
        entered=entered,
        newborn=newborn,
        missing_ids=left["ids"][missing],
        birth_ids=right["ids"][newborn],
        entered_ids=right["ids"][entered],
        mass_before=old[i],
        mass_after=new[j],
        birth_dates_available=born is not None,
        total_before=old.sum(),
        total_after=new.sum(),
        missing_mass=old[missing].sum(),
        birth_mass=new[newborn].sum(),
        entered_mass=new[entered].sum(),
        axis_tilt=angle,
        comparable=bool(angle <= max_tilt + 1e-12),
        gap=gap,
        dt=SimArray(right["time_gyr"] - left["time_gyr"], "Gyr"),
    )
