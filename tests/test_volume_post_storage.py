"""Portable channel bundles for a measured gas scene and an aligned image stack."""

import numpy as np
import pytest

from pynbodyext.calculate.store.codec import ValueCodec
from pynbodyext.plot.image import ImageData
from pynbodyext.imaging.volume import MultibandImage


def test_ordered_bands_are_portable_and_continue_through_image_post():
    codec = ValueCodec(portable_only=True)
    obs = MultibandImage(
        {name: ImageData(np.full((3, 4), index + 1.0), units="K") for index, name in enumerate("zrig")}
    )
    result = obs.expose(1.2).noise(sigma=0.1, seed=2)
    payload = codec.encode(result)
    assert payload["__kind"] == "multiband_v1"
    saved = codec.decode(payload)
    assert isinstance(saved, MultibandImage)
    assert saved.bands == ("z", "r", "i", "g")
    assert saved["r"].ops == result["r"].ops
    assert saved["r"].post.gini() == pytest.approx(result["r"].gini())
    np.testing.assert_array_equal(saved.color("g", "i").data, result.color("g", "i").data)
    invalid = {"__kind": "multiband_v1", "data": codec.encode((("g", result["g"]), ("g", result["r"])))}
    with pytest.raises(ValueError, match="duplicate"):
        codec.decode(invalid)


@pytest.mark.data
def test_agora_volume_and_multiband_round_trip(_test_data):
    from examples.render_volume import build_scene, velocity_transfer

    scene, camera, _ = build_scene(_test_data / "arepo" / "agora_100.hdf5", resolution=(48, 32, 24))
    smooth = scene.smooth("600 pc", field="density")
    gradient = smooth.post.gradient(axis="z", field="density")
    plane = gradient.slice("z", 12, field="density")
    assert np.isfinite(plane.data).any()
    assert plane.units.ratio("Msol kpc^-4") == pytest.approx(1)
    frame = smooth.render(camera, velocity_transfer(0.45))
    obs = frame.multiband().psf(fwhm="1 kpc").expose({"R": 1.5, "G": 1, "B": 0.75})
    codec = ValueCodec(portable_only=True)
    saved = codec.decode(codec.encode(obs))
    np.testing.assert_allclose(saved.to_rgb(softening=0.01), obs.to_rgb(softening=0.01))
    assert np.isfinite(saved["G"].post.gini())
    assert np.isfinite(saved.ratio("R", "G").data).any()
