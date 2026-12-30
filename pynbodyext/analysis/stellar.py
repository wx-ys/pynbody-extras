"""Portable stellar orbital features and component memberships."""

from collections.abc import Sequence
from typing import TYPE_CHECKING, Any

import numpy as np
from pynbody import family
from pynbody.array import SimArray
from pynbody.snapshot import SimSnap

from pynbodyext.analysis.orbits import OrbitTrack
from pynbodyext.analysis.stellar_features import stellar_ids
from pynbodyext.calculate.store.measurements import Measurement
from pynbodyext.kernels.stellar_classification import classify, custom_membership
from pynbodyext.util._particle_fields import ParticleFamilyView
from pynbodyext.util.arrays import match_ids, scalar_in_units

if TYPE_CHECKING:
    from pynbodyext.analysis.potential import PotentialModel

__all__ = ["StellarFeatures", "StellarComponents"]


class StellarFeatures(Measurement):
    """Specific energy and angular momenta of identified stars in a common frozen field.

    Attributes
    ----------
    ids, indices : ndarray
        Unique supplied integer IDs and row indices in the active view.
    position, velocity, mass : SimArray
        Centred positions (N, 3) in kpc, rest velocities (N, 3) in km/s
        and stellar masses (N,) in Msol.
    potential, source_counts : PotentialModel and dict
        Detached field and fitted family counts, empty counts for an explicit model.
    potential_quality, in_sample_bounds, circle_in_sample_bounds : optional
        Adaptive decision and per-star coverage of the target and the complete
        energy-matched circle. A missing circle has false coverage. Failed
        budgets add a warning and retain raw circularities.
    center, bulk_velocity, axis : array-like
        Origin in kpc, velocity zero in km/s and unit normal. An unresolved
        automatic axis has three NaNs.
    phi, energy, energy_scale : SimArray
        Potential, total specific energy and positive normalization in (km/s)².
    j, jz, jp, jc : SimArray
        Vector (N, 3), signed projection, nonnegative in-plane magnitude
        and matched circular angular momentum (N,) in kpc km/s.
    epsilon, jp_over_jc, energy_fraction, epsilon_local : ndarray
        Dimensionless jz/jc(E), jp/jc(E), E/energy_scale and jz/(R vc(R)).
    valid, reason, reasons : ndarray and tuple
        Eligibility, per-star integer status and matching names. Invalid
        rows stay in the result with undefined ratios set to NaN.
    curve, diagnostics, warnings : dict and tuple
        Circular orbit samples, mass fractions and sensitivity indicators.
    m2_profiles : tuple of dict
        Two ring measurements with support, harmonics and phase coherence,
        or an empty tuple when the stars cannot support a radial check.
        A coherent pattern alone does not establish a bar or trapped orbits.
    poles : dict
        Bound nonradial mass coverage, ordered pole tensor eigenvalues, unsigned
        principal axis and mass fractions within 30 degrees of each end.

    See Also
    --------
    StellarKinematics : Measure stars in a combined potential.
    StellarComponents : Classify a saved set of stellar features.

    Notes
    -----
    Use positions in the model frame. Energies refer to zero at infinity.
    The azimuthal average defines a reference curve for a general potential.
    A local speed ratio does not determine the matched orbit.

    Examples
    --------
    Given a centred galaxy sim with gas, stars and dark matter,

    >>> from pynbodyext.properties import StellarKinematics
    >>> stars = StellarKinematics()(sim)
    >>> assert len(stars.epsilon) == len(stars.ids)
    """

    if TYPE_CHECKING:
        potential_quality: dict[str, Any]
        in_sample_bounds: np.ndarray
        circle_in_sample_bounds: np.ndarray
        ids: np.ndarray
        indices: np.ndarray
        position: SimArray
        velocity: SimArray
        mass: SimArray
        id_field: str
        potential: PotentialModel
        source_counts: dict[str, int]
        center: SimArray
        bulk_velocity: SimArray
        aperture: float | None
        box_size: float | None
        axis: np.ndarray
        auto_axis: bool
        spin: float
        m2_profiles: tuple[dict[str, Any], ...]
        poles: dict[str, Any]
        diagnostics: dict[str, float]
        curve: dict[str, np.ndarray]
        nphi: int
        phi: SimArray
        energy: SimArray
        energy_scale: SimArray
        energy_fraction: np.ndarray
        j: SimArray
        jz: SimArray
        jp: SimArray
        jc: SimArray
        circular_radius: SimArray
        cylindrical_radius: SimArray
        epsilon: np.ndarray
        jp_over_jc: np.ndarray
        epsilon_local: np.ndarray
        valid: np.ndarray
        reason: np.ndarray
        reasons: tuple[str, ...]
        formation: SimArray | None
        formation_kind: str
        formation_field: str | None
        warnings: tuple[str, ...]

    def orbits(self, ids: Any, *, dt: Any, steps: int, **options: Any) -> OrbitTrack:
        """Integrate requested IDs in query order with the stored model and rest frame.

        Parameters
        ----------
        ids : array-like
            One or more measured integer identifiers with covered positions.
        dt, steps : time and int
            Output step in Myr and total number of integration steps.
        **options
            Additional integrate_orbit settings including method and pattern_speed.

        Returns
        -------
        OrbitTrack
            Trajectories in the original Cartesian basis. Use frequency_map
            on the track to inspect stability and candidate families separately.

        Notes
        -----
        The default leapfrog step must resolve pericentre. For eccentric
        orbits compare smaller steps or pass method="dop853" for adaptive
        internal steps. Inspect max_relative_error before using frequencies.
        """
        i, j = match_ids(self.ids, ids)
        if not len(i) or len(j) != len(ids) or (self.reason[i] == 1).any():
            raise ValueError("Request measured stellar IDs with field coverage.")
        return self.potential.integrate(self.position[i], self.velocity[i], dt=dt, steps=steps, **options)

    def decompose(
        self,
        method: str = "gmm",
        *,
        n_components: int | None = None,
        weight: Any = "number",
        seed: int = 0,
        min_probability: float = 0.0,
        **options: Any,
    ) -> "StellarComponents":
        """Classify measured stars without reading the source snapshot again.

        Parameters
        ----------
        method : {"gmm", "circularity", "poles", "abadi", "jehistogram", "zana"}, default "gmm"
            Fit a full-covariance mixture, threshold circularity, mirror its
            distribution, mirror within energy bins or mirror across an energy split.
            The poles method separates two opposite angular momentum cones.
        n_components : int, optional
            Fix the Gaussian count. By default use modified BIC.
        weight : str or array-like, default "number"
            Use number, mass or one finite nonnegative relative weight per row.
        seed : int, default 0
            Nonnegative seed for mixture initialization, subsampling and mirror draws.
        min_probability : float, default 0
            Reject assignments with lower physical membership probability.
        **options
            Method settings as in StellarDecomposition.model_options, passed directly as keywords.

        Returns
        -------
        StellarComponents
            Aligned labels, probabilities, fit diagnostics and original features.
        """
        return StellarComponents(
            features=self, **classify(self, method, n_components, weight, seed, min_probability, options)
        )

    def with_membership(
        self, names: Sequence[str], probabilities: Any, *, rule: str, min_probability: float = 0.0
    ) -> "StellarComponents":
        """Wrap an independent classification in the same portable result.

        Parameters
        ----------
        names : sequence of str
            Distinct component names. The name unclassified is reserved.
        probabilities : array-like
            Nonnegative (N, C) matrix in measurement order. Use a unit sum
            per proposal and zero for abstentions and invalid features.
        rule : str
            Stable identifier including the decision rule version.
        min_probability : float, default 0
            Minimum probability of the most likely component, ties in column order.

        Returns
        -------
        StellarComponents
            Membership and diagnostics. A saved result contains the rule
            identifier and probabilities. Use a postprocessor for a rerunnable recipe.
        """
        if isinstance(names, str):
            raise ValueError("Supply a sequence of component names.")
        return StellarComponents(
            features=self, **custom_membership(self, tuple(names), probabilities, rule, min_probability)
        )


class StellarComponents(Measurement):
    """Particle membership, physical grouping and statistical diagnostics for one stellar sample.

    Attributes
    ----------
    features : StellarFeatures
        Original measured rows, stellar masses, field and frame.
    names, labels : tuple and ndarray
        Component column names and integer column per star. Code -1 is unclassified.
    probabilities, assigned_probability, entropy : ndarray
        Membership matrix (N, C), probability of the proposed hard assignment
        and entropy in nats. A low-confidence rejection retains its probabilities.
        Ineligible rows have zero probability sum and NaN entropy.
    cluster_labels, cluster_probabilities : ndarray
        Most likely Gaussian per row and its full (N, K) responsibilities.
        K is zero for non-mixture methods. A missing cluster has code -1.
    status, statuses : ndarray and tuple
        Membership status codes and meanings. Consult features.reason for invalid rows.
    model, search, settings : dict
        Fitted parameters, candidate diagnostics and normalized estimator settings.
        For multiple mixture starts, search["restart_agreement"] gives the
        fraction at the selected count agreeing with the best physical label
        before rejection for each eligible star. Ineligible rows have NaN.
    warnings : tuple
        Applicability and fit warnings. These flags cannot establish a bar or an orbit family.

    See Also
    --------
    StellarDecomposition : Specify the model and classification settings.
    component_history : Track aligned stellar IDs across observations.

    Notes
    -----
    Component identity uses names. Compare different methods with explicit
    scientific definitions. Mixture probabilities are conditional on the
    fitted model and histogram probabilities describe randomized assignment.

    Examples
    --------
    Given a measured StellarFeatures object named f,

    >>> result = f.decompose("jehistogram")
    >>> assert result.probabilities.shape == (len(f.ids), 2)
    """

    if TYPE_CHECKING:
        features: StellarFeatures
        method: str
        weighting: str
        custom_weight: np.ndarray | None
        seed: int | None
        names: tuple[str, ...]
        labels: np.ndarray
        probabilities: np.ndarray
        assigned_probability: np.ndarray
        entropy: np.ndarray
        cluster_labels: np.ndarray
        cluster_probabilities: np.ndarray
        settings: dict[str, Any]
        model: dict[str, Any]
        search: dict[str, Any]
        warnings: tuple[str, ...]
        min_probability: float
        status: np.ndarray
        statuses: tuple[str, ...]

    @property
    def ids(self) -> np.ndarray:
        """Return the original stellar IDs in membership order."""
        return self.features.ids

    def masses(self, *, soft: bool = False) -> dict[str, SimArray]:
        """Sum physical Msol by component, including an unclassified remainder.

        With soft=True use membership expectations, including low-confidence
        proposals. Only rows without probabilities remain unclassified then.
        """
        mass = np.asarray(self.features.mass.in_units("Msol"), dtype=float)
        if soft:
            values = self.probabilities.T @ mass
            other = mass[self.probabilities.sum(axis=1) == 0].sum()
        else:
            other, *totals = np.bincount(self.labels.astype(int) + 1, mass, minlength=len(self.names) + 1)
            values = np.asarray(totals)
        result = {key: SimArray(value, "Msol") for key, value in zip(self.names, values, strict=True)}
        result["unclassified"] = SimArray(other, "Msol")
        return result

    def _label(self, component: str) -> int:
        if component == "unclassified":
            return -1
        if component not in self.names:
            raise ValueError(f"Unknown component {component!r}. Choose from {self.names} or unclassified.")
        return self.names.index(component)

    def particle_array(self, sim: SimSnap, component: str | None = None) -> SimArray:
        """Align by exact stellar ID to any view of the same snapshot.

        Return detached integer labels by default. Use a component name
        for probabilities. Nonstars and unmeasured rows have label -2 or
        probability NaN. No field is installed on the input.
        """
        stars = ParticleFamilyView(sim, family.star)
        ids = stellar_ids(stars, self.features.id_field, unique=False)
        i, j = match_ids(self.ids, ids)
        rows = stars.get_index_list(sim)[j]
        if component is None:
            result = np.full(len(sim), -2, dtype=self.labels.dtype)
            result[rows] = self.labels[i]
        else:
            code = self._label(component)
            result = np.full(len(sim), np.nan)
            result[rows] = self.probabilities[i, code] if code >= 0 else self.probabilities[i].sum(axis=1) == 0
        return SimArray(result, "1")

    def mask(self, sim: SimSnap, component: str, *, probability: float | None = None) -> np.ndarray:
        """Select a hard component or stars with probability at least the given positive threshold."""
        if probability is None:
            return np.asarray(self.particle_array(sim)) == self._label(component)
        cut = scalar_in_units(probability, None, "probability")
        if not 0 < cut <= 1:
            raise ValueError("probability must be in (0, 1].")
        return np.asarray(self.particle_array(sim, component)) >= cut

    def select(self, sim: SimSnap, component: str, *, probability: float | None = None) -> SimSnap:
        """Return a native stellar view in input order using the hard label or a probability threshold."""
        return ParticleFamilyView(sim[self.mask(sim, component, probability=probability)], family.star)
