"""Classify the output of a stellar kinematics measurement."""

from collections.abc import Mapping
from typing import Any

from pynbodyext.analysis.stellar import StellarComponents, StellarFeatures
from pynbodyext.calculate.bins.observations import Observation
from pynbodyext.calculate.nodes.base import CalculatorBase  # noqa: F401 - generated annotation
from pynbodyext.calculate.nodes.postprocessors import PostprocessorBase
from pynbodyext.calculate.params.fields import Param, record_init_value
from pynbodyext.kernels.stellar_classification import settings

__all__ = ["StellarDecomposition", "StellarMaps"]


@PostprocessorBase.dataclass
class StellarDecomposition(PostprocessorBase[StellarComponents]):
    """Assign physical component probabilities and labels to identified stars.

    Parameters
    ----------
    method : {"gmm", "circularity", "poles", "abadi", "jehistogram", "zana"}, default "gmm"
        Mixture, hard signed cut, orbital pole cones, mirrored circularity, joint mirroring
        in energy or an energy split followed by mirroring.
    source : calculator
        Supply StellarFeatures, typically from StellarKinematics.
    n_components : int, optional
        Fixed Gaussian count. By default search 2 through 15 using modified BIC.
    weight : str or array-like, default "number"
        Fit by number, "mass" or one nonnegative weight per measured star.
        Zero weights abstain. Mass reports always use physical stellar masses.
    seed : int, default 0
        Nonnegative seed for initialization, fitting subsets and mirrored draws.
    min_probability : float, default 0
        Minimum assigned probability for retaining the hard label, in [0, 1].
    model_options : mapping, optional
        Method-specific settings. Configure columns, criterion, bic_threshold,
        fit_limit, warm_cut, cold_cut, counter_cut and energy_cut for mixtures.
        Mixtures use three starts per candidate by default. Set restarts to
        one to skip comparing physical assignments across starts.
        Configure circularity_bins, energy_bins or energy_cut for matching,
        disk_cut for the signed cut and energy split, or cone_angle (degrees)
        and min_j for pole selection. Set ratio_limit for strict upper
        bounds on both absolute circularity and jp/jc (1.5 for zana and
        None for other methods). See the method guide.

    Returns
    -------
    StellarComponents
        The value of calc.run(sim) retains the source, fit and diagnostics,
        physical labels (-1 when unclassified) and conditional probabilities.

    See Also
    --------
    StellarKinematics : Specify the gravitational sources and stellar sample.
    StellarFeatures.decompose : Refit stored features directly.

    Notes
    -----
    The default fits full covariances in (jz/jc, jp/jc, E/|Emin|).
    Sum probabilities of Gaussians with similar centres before classifying.
    Negative circularities in a distinct opposite disk violate the symmetry
    assumption of all three reflection methods. No estimator identifies
    trapped orbits. Inspect diagnostics and alternate fits.

    Examples
    --------
    For a centred galaxy sim with an adequate mass selection,

    >>> from pynbodyext.properties import StellarKinematics, StellarDecomposition
    >>> plan = StellarDecomposition("abadi", source=StellarKinematics())
    >>> assert len(plan(sim).labels) == len(sim.star)
    """

    signature_name = "pynbodyext.properties.StellarDecomposition"

    method: str = "gmm"
    n_components: int | None = Param.static(default=None, kw_only=True)
    weight: Any = Param.static(default="number", kw_only=True)
    seed: int = Param.static(default=0, kw_only=True)
    min_probability: float = Param.static(default=0.0, kw_only=True)
    model_options: Mapping[str, Any] | None = Param.static(default=None, kw_only=True)

    def __post_init__(self) -> None:
        if self.model_options is not None and not isinstance(self.model_options, Mapping):
            raise ValueError("model_options must be a mapping.")
        options = dict(self.model_options or {})
        settings(self.method, self.n_components, self.seed, self.min_probability, options)
        self.model_options = options
        record_init_value(self, "model_options", options)

    def process(self, value: Any) -> StellarComponents:
        """Reuse one measured stellar field without reading particle data."""
        if not isinstance(value, StellarFeatures):
            raise TypeError("source must return StellarFeatures.")
        return value.decompose(
            self.method,
            n_components=self.n_components,
            weight=self.weight,
            seed=self.seed,
            min_probability=self.min_probability,
            **(self.model_options or {}),
        )


@PostprocessorBase.dataclass
class StellarMaps(PostprocessorBase[Observation]):
    """Project measured stellar populations on one orthographic detector.

    Parameters
    ----------
    source : calculator
        A source of StellarComponents or StellarFeatures.
    map_options : mapping, optional
        Static stellar_maps settings. Use a camera dictionary from Camera.to_dict()
        for a fixed view, or choose a view relative to the measured pole.

    Returns
    -------
    Observation
        Named physical maps and mass budgets for the same selected stellar rows.

    See Also
    --------
    StellarDecomposition : Prepare mutually exclusive populations.

    Notes
    -----
    Use one graph for shared upstream work. A live parent view for unmeasured
    stellar rows can be supplied only when mapping an already measured result.

    Examples
    --------
    >>> from pynbodyext.properties import StellarKinematics, StellarMaps
    >>> plan = StellarMaps(source=StellarKinematics(), map_options={"fields": "mass"})
    >>> assert plan(sim).image("total.mass").shape == (256, 256)
    """

    signature_name = "pynbodyext.properties.StellarMaps"
    signature_version = 1
    map_options: Mapping[str, Any] | None = Param.static(default=None, kw_only=True)

    def __post_init__(self) -> None:
        from pynbodyext.util.camera import Camera

        opts = dict(self.map_options or {})
        if "sim" in opts:
            raise ValueError("Supply a wider live view only to an eager measurement.")
        if isinstance(opts.get("view"), Camera):
            opts["view"] = opts["view"].to_dict()
        self.map_options = opts
        record_init_value(self, "map_options", opts)

    def process(self, value: Any) -> Observation:
        """Measure maps without changing the upstream selection or frame."""
        from pynbodyext.analysis.stellar_maps import project_stars
        from pynbodyext.util.camera import Camera

        options = dict(self.map_options or {})
        if isinstance(options.get("view"), Mapping):
            options["view"] = Camera.from_dict(options["view"])
        return project_stars(value, **options)
