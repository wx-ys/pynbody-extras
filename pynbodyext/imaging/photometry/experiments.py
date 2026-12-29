"""Seeded injection recovery and conditional parametric bootstrap on detector images."""

from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING, Any

import numpy as np

from pynbodyext.imaging.image import add_noise, add_poisson_noise
from pynbodyext.util._integers import as_integer

from ._data import _field, _selection, detectors
from ._fit import fit
from ._model import in_band

if TYPE_CHECKING:
    from collections.abc import Iterator

    from pynbodyext.imaging.image import ImageData

    from ._model import Model
    from .result import PhotometricFit


def recover(
    expectation: ImageData | Mapping[str, ImageData],
    models: Mapping[str, Model],
    *,
    draws: int = 1,
    seed: int = 0,
    variance: Any = None,
    objective: str = "auto",
    **settings: Any,
) -> Iterator[dict[str, PhotometricFit]]:
    """Fit all candidate models to each common noisy realization of a known expectation.

    Parameters
    ----------
    expectation : ImageData or mapping
        Noiseless observed pixels including PSF and background. Use render at
        higher order for a known injection, a calibrated mock, or a previous
        fit's total model for a conditional parametric bootstrap.
    models : mapping
        Candidate names and model specifications for fit.
    draws : int, optional
        Number of independent realizations. Results are streamed per draw.
    seed : int, optional
        Fix the noise stream and repeat the same optimizer starts across draws.
    variance : scalar, image or mapping, optional
        Known independent Gaussian variance in squared input units.
    objective : str, optional
        Choose poisson for raw expected counts or supply Gaussian variance.
    **settings : keyword arguments
        Shared fit settings. Pass the same PSF and known background used to
        make the expectation. These act on the fitted model only.

    Yields
    ------
    dict
        One PhotometricFit per candidate on identical noisy pixels. Check
        convergence and retain failed trials when estimating selection bias.

    Notes
    -----
    Repeat for different projections, PSFs, depths or injected light ratios.
    Count sampling includes the supplied background. No extra image smoothing
    or sky subtraction is applied. Scatter is conditional on the input model.

    Examples
    --------
    >>> import numpy as np
    >>> from pynbodyext.imaging.image import ImageData
    >>> from pynbodyext.imaging.photometry import recover
    >>> expected = ImageData(np.array([[20.0]]))
    >>> trials = recover(
    ...     expected, {"star": "point"}, objective="poisson", fixed={"point.x0": 0.5, "point.y0": 0.5}, draws=2
    ... )
    >>> assert len([t["star"].params["point.flux"] for t in trials]) == 2
    """
    if not isinstance(models, Mapping) or not models:
        raise ValueError("Supply a nonempty mapping of candidate models.")
    if not (
        (objective == "poisson" and variance is None) or (objective in ("auto", "gaussian") and variance is not None)
    ):
        raise ValueError("Recovery requires Gaussian variance or Poisson counts.")
    images = detectors(expectation)
    names = tuple(images)
    sigma = {}
    for name, image in images.items():
        if variance is not None:
            var = _field(in_band(variance, name, names), image, "variance")
            sigma[name] = np.sqrt(np.maximum(var, 0))
    rng = np.random.default_rng(as_integer(seed, "seed", 0))
    for index in range(as_integer(draws, "draws")):
        observed = {}
        for name, image in images.items():
            if objective == "poisson":
                mask = _selection(in_band(settings.get("mask"), name, names), image)
                data = add_poisson_noise(image.data, mask=mask, rng=rng)
            else:
                data = add_noise(image.data, sigma=sigma[name], rng=rng)
            observed[name] = image._derived(data, "photometric_draw", {"seed": seed, "index": index})
        yield {
            key: fit(
                observed[""] if "" in observed else observed,
                model,
                objective=objective,
                variance=variance,
                seed=seed,
                **settings,
            )
            for key, model in models.items()
        }
