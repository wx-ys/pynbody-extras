"""ADR-056 keeps image measurements independent of the drawing stack."""

import subprocess
import sys

import pytest


@pytest.mark.parametrize("calculate_first", [True, False])
def test_processing_stays_numerical_until_a_draw(calculate_first):
    code = f"""
import sys
import numpy as np
if {calculate_first}:
    import pynbodyext.calculate
from pynbodyext.imaging import image

source = image.ImageData(np.arange(12.0).reshape(3, 4), units="K")
views = image.ImageData.views()
assert views["display"] is type(source.display)
assert "K" in repr(source)
stretched = source.display.normalize()
np.testing.assert_allclose(stretched.data, source.data / 11)
assert stretched.ops[-1].name == "normalize"
assert source.process.smooth.gaussian(fwhm=1).shape == (3, 4)
if not {calculate_first}:
    assert "pynbodyext.calculate" not in sys.modules
    import pynbodyext.calculate
assert source.post.image is source
assert "matplotlib" not in sys.modules
assert "pynbodyext.plot" not in sys.modules
artist = source.display.draw()
from pynbodyext.plot import image as drawing
assert image.ImageData.__module__ == "pynbodyext.imaging.image.data"
for name in image.__all__:
    assert getattr(image, name) is getattr(drawing, name), name
assert image.ImageData is drawing.ImageData
assert image.OPERATIONS is drawing.OPERATIONS
assert type(source.display) is views["display"]
np.testing.assert_array_equal(artist.get_array(), source.data)
"""
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert result.returncode == 0, result.stderr
