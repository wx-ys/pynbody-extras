"""Historical imports for clumps."""

from pynbodyext.extensions.postprocessors.clumps import ImageClumps as ImageClumps, segment_image as segment_image
from pynbodyext.extensions.properties.clumps import ParticleClumps as ParticleClumps

__all__ = ["ImageClumps", "ParticleClumps", "segment_image"]
