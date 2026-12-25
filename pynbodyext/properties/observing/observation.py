"""Historical imports for observation."""

from pynbodyext.extensions._shared.observation import (
    _background as _background,
    _distance as _distance,
    _positive as _positive,
)
from pynbodyext.extensions.postprocessors.observation import (
    XRayObservation as XRayObservation,
    absorption_path as absorption_path,
    observation_geometry as observation_geometry,
    survey_volume as survey_volume,
    xray_observation as xray_observation,
)

__all__ = ["XRayObservation", "absorption_path", "observation_geometry", "survey_volume", "xray_observation"]
