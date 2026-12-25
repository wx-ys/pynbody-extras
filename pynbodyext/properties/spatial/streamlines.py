"""Historical imports for streamlines."""

from pynbodyext.extensions._shared.streamlines import streamline as streamline
from pynbodyext.extensions.postprocessors.streamlines import Streamline as Streamline
from pynbodyext.extensions.properties.streamlines import SPHStreamline as SPHStreamline

__all__ = ["Streamline", "streamline", "SPHStreamline"]
