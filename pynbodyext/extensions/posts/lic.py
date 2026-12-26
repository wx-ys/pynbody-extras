"""Bind a line integral convolution to two components from one measurement."""

from __future__ import annotations

from dataclasses import KW_ONLY, dataclass
from typing import Any, cast

from pynbodyext.calculate.bins.archive import SavedBins
from pynbodyext.calculate.bins.images import (
    ImageData,  # noqa: TC001 - deferred image annotation
    ImagePlan,
    image_type,  # noqa: F401 - resolve ImageData on inspection
)
from pynbodyext.calculate.bins.observations import Observation
from pynbodyext.calculate.nodes.base import CalculatorBase  # noqa: TC001 - public annotation
from pynbodyext.calculate.nodes.post import Post
from pynbodyext.util.camera import Camera


@dataclass(frozen=True)
class LineIntegralConvolution(Post[SavedBins[Any] | Observation, "ImageData"], name="lic", version=1):
    """Trace the orientation of two measured vector components with line integral convolution.

    Use apply on a two-dimensional SavedBins or an orthographic Observation.
    Select both components on the same grid, with matching weights and finite
    support. Supply the components in the detector frame. Bind the operation
    to one source calculator to retain the field names and settings for replay.

    Parameters
    ----------
    horizontal : str
        Name of the component along the first bin axis or camera right.
    vertical : str
        Name of the component along the second bin axis or camera up.
    steps : int, default 16
        Positive maximum number of samples in each direction from a pixel.
    step : float, default 1.0
        Distance between samples in pixels, greater than zero and at most one.
    method : {"classic", "fast", "enhanced", "olic", "frolic"}, default "classic"
        Direct, shared-streamline, enhanced or oriented texture generation.
    kernel : {"hann", "box"} or None, optional
        Symmetric window, default Hann. Omit for the oriented methods.
    density : float or None, optional
        Droplet probability in (0, 1] for olic and frolic, default 0.005.
    seed : int, default 0
        Nonnegative random seed for the input noise.

    Returns
    -------
    ImageData
        A dimensionless texture in (ny, nx) order on the original uniform
        detector. Invalid or zero vectors give NaN. Binding returns an
        ImagePlan whose .run(sim).value is the texture.

    Notes
    -----
    The texture averages seeded noise along a streamline through each
    pixel. Symmetric weights give the same orientation for either vector
    sign. The oriented methods brighten downstream. Use a signed field
    for the radial velocity and separate measurements for speed.
    Saved grids must already contain both columns.

    Examples
    --------
    >>> import numpy as np
    >>> from pynbodyext import viz
    >>> from pynbodyext.extensions.posts.lic import LineIntegralConvolution
    >>> gas = viz.VoronoiVolume([[0, 0, 0]], vx=[3], vy=[4], vz=[0])
    >>> camera = viz.Camera((0, 0, 0), (0, 0, 1), (6, 4), 2, (6, 4))
    >>> view = viz.view(camera).vector("vel", components=("vx", "vy", "vz"))
    >>> obs = view.mean("vel.horizontal", name="u").mean("vel.vertical", name="v").apply(gas)
    >>> texture = LineIntegralConvolution("u", "v", seed=7).apply(obs)
    >>> assert texture.shape == (4, 6) and np.isfinite(texture.data).all()
    """

    horizontal: str
    vertical: str
    _: KW_ONLY
    steps: int = 16
    step: float = 1.0
    method: str = "classic"
    kernel: str | None = None
    density: float | None = None
    seed: int = 0

    def __post_init__(self) -> None:
        from pynbodyext.imaging.image.lic import _validate_settings

        if not all(isinstance(key, str) and key.strip() for key in (self.horizontal, self.vertical)):
            raise ValueError("Supply nonempty horizontal and vertical component names.")
        _validate_settings(self.steps, self.step, self.kernel, self.seed, self.method, self.density)
        if self.method in ("olic", "frolic"):
            if self.density is None:
                object.__setattr__(self, "density", 0.005)
        elif self.kernel is None:
            object.__setattr__(self, "kernel", "hann")

    def _node_type(self) -> type[ImagePlan]:
        return ImagePlan

    def __call__(self, source: CalculatorBase[Any, Any]) -> ImagePlan:
        """Bind both component names to a saved-grid or observation calculator."""
        return cast("ImagePlan", super().__call__(source))

    def process(self, value: SavedBins[Any] | Observation) -> ImageData:
        """Select two oriented images without reading particles or tracing new rays."""
        from pynbodyext.imaging.image import line_integral_convolution

        if isinstance(value, Observation):
            if Camera.from_dict(value.camera).projection != "orthographic":
                raise ValueError("LIC requires an orthographic detector.")
            u, v = value.image(self.horizontal), value.image(self.vertical)
        elif isinstance(value, SavedBins):
            if value.ndim != 2:
                raise ValueError("LIC requires a 2-D saved grid.")
            u, v = value[self.horizontal].image, value[self.vertical].image
        else:
            raise TypeError("LIC requires an Observation or SavedBins. Use grid.select() to save both columns.")
        return line_integral_convolution(
            u,
            v,
            steps=self.steps,
            step=self.step,
            method=self.method,
            kernel=self.kernel,
            density=self.density,
            seed=self.seed,
        )
