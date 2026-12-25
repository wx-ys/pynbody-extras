"""Detached pattern-speed measurement and its uncertainties."""

from typing import Any

from pynbody.array import SimArray

from pynbodyext.calculate.store.measurements import Measurement


class DehnenResult(Measurement):
    """Report a windowed harmonic's orientation, rate and sampling uncertainty.

    Attributes
    ----------
    detected : bool
        True for a measurable mode in the selected region. A fixed window
        bypasses automatic bar detection.
    method, version : str
        Estimator ``"dehnen"`` and reference implementation version ``"0.6.3"``.
    selection : {"fft", "direct", "fixed"}
        Automatic search method or an imposed radial window.
    reason : str or None
        Failure code such as ``"too_few_particles"`` or ``"weak_signal"``,
        or None on success.
    mode : int
        Positive harmonic order measured in the final window.
    count : int
        Number of particles selected for the final window, zero if absent.
    R0, Rm, R1 : SimArray
        Effective inner edge, centre and outer edge in kpc.
    angle, angle_error : SimArray
        Orientation in [0, 2 pi / mode) and its standard error, both in rad.
    pattern_speed, pattern_speed_error : SimArray
        Signed rate and its standard error in km s^-1 kpc^-1. Positive
        rotation is from +x to +y in the supplied frame.
    angle_speed_correlation : float
        Correlation of angle and rate errors, NaN if either error is zero.
    disc : dict, optional
        Overlapping search windows, available with diagnostics after an
        automatic search. Direct analysis includes errors by window.
    moments : dict, optional
        Fixed-window mean and covariance when computed with diagnostics.
        ``rotating`` stores the reference rate and corresponding moments
        after subtracting it.

    See Also
    --------
    DehnenBar : Choose the region and measure the particle flux term.

    Notes
    -----
    Check ``detected`` before interpreting the angle or rate. Both and their
    errors are NaN on failure. Errors condition on the window and frame.
    Diagnostics retain no snapshot reference.

    Examples
    --------
    For a centred, face-on stellar sample ``sim``, inspect a fixed window.

    >>> from pynbodyext.properties import DehnenBar
    >>> result = DehnenBar(region=(0, 4, 2), diagnostics=True)(sim)
    >>> result.selection
    'fixed'
    >>> uncertainty = result.pattern_speed_error if result.detected else None
    """

    detected: bool
    method: str
    version: str
    selection: str
    reason: str | None
    mode: int
    count: int
    R0: SimArray
    Rm: SimArray
    R1: SimArray
    angle: SimArray
    angle_error: SimArray
    pattern_speed: SimArray
    pattern_speed_error: SimArray
    angle_speed_correlation: float
    disc: dict[str, Any]
    moments: dict[str, Any]
