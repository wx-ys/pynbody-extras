"""Check binding, replay and detached measurement of elliptical isophotes."""

import numpy as np
import pynbody
import pytest
from native_helpers import require_native
from pynbody.array import SimArray

from pynbodyext.calculate import Bin1D, CalculatorBase, FitIsophotes, ImagePost, calculator_from_signature
from pynbodyext.calculate.store.codec import ValueCodec
from pynbodyext.imaging.image import IsophoteList


def test_isophote_plan_freezes_radii_and_mask_for_replay():
    image = (Bin1D("x", 0, 42, 42) @ Bin1D("y", 0, 32, 32))["mass.sum"].image
    radii = np.array([4.0, 8.0, 12.0])
    mask = np.ones((32, 42), dtype=bool)
    mask[6, 9] = False
    fit = image.fit_isophotes(radii, sma0=8, mask=mask, fix_pa=True, pa=0.3)
    assert ImagePost.available()["fit_isophotes"] is FitIsophotes
    op = FitIsophotes(radii, sma0=8, mask=mask, fix_pa=True, pa=0.3)
    signature = fit.to_signature(inline_array_bytes=op.mask.nbytes)
    unmasked = image.fit_isophotes(radii, sma0=8)
    key = unmasked.signature_key
    radii[:] = 0
    mask[:] = False
    assert op.sma == (4.0, 8.0, 12.0)
    assert not op.mask.flags.writeable and op.mask.sum() == mask.size - 1
    assert op(image).to_signature().hash == fit.to_signature().hash
    assert image.fit_isophotes([4, 8, 12], sma0=8).signature_key == key
    assert image.fit_isophotes([4, 8, 11], sma0=8).signature_key != key
    assert CalculatorBase.from_key(key).signature_key == key
    restored = calculator_from_signature(signature)
    assert restored.operation == "image.fit_isophotes"
    assert restored.version == 3
    assert restored.settings["sma"] == op.sma
    np.testing.assert_array_equal(restored.settings["mask"], op.mask)


@pytest.mark.parametrize(
    "radii", [np.ones((2, 1)), np.ma.array([2, 3], mask=[False, True]), SimArray([2, 3], "kpc"), ["4", "8"]]
)
def test_binding_cannot_strip_radius_metadata_or_coerce_invalid_shapes(radii):
    with pytest.raises(ValueError, match="sma"):
        ImagePost.available()["fit_isophotes"](sma=radii)


def test_isophotes_match_typed_mask_and_portable_profile():
    require_native()
    y, x = np.indices((37, 51))
    sim = pynbody.new(star=x.size)
    sim["pos"] = SimArray(np.c_[x.ravel() + 0.5, y.ravel() + 0.5, np.zeros(x.size)], "kpc")
    mass = np.exp(-((x - 23) ** 2 + ((y - 17) / 0.75) ** 2) / 128)
    mass[17, 31] = 0
    sim["mass"] = SimArray(mass.ravel(), "Msol")
    source = (Bin1D("x", 0, 51, 51) @ Bin1D("y", 0, 37, 37))["mass.sum"]
    field = source(sim)
    settings = {
        "sma": (5.0, 8.0, 11.0),
        "x0": 23.5,
        "y0": 17.5,
        "eps": 0.25,
        "fix_center": True,
        "fix_pa": True,
        "fix_eps": True,
    }
    expected = field.image.fit_isophotes(**settings, mask=mass > 0)
    assert expected["valid"].all() and expected["nflag"][1] > 0
    np.testing.assert_array_equal(expected["stop_code"], 4)
    plan = source.image.post.fit_isophotes(**settings, mask=field > 0)
    # The default 128-byte signature budget stores large masks by hash only.
    replayed = calculator_from_signature(plan.to_signature(inline_array_bytes=plan.settings["mask"].nbytes))(sim)
    codec = ValueCodec(portable_only=True)
    stored = codec.decode(codec.encode(replayed))
    for actual in (field.image.post.fit_isophotes(**settings, mask=field > 0), replayed, stored):
        assert isinstance(actual, IsophoteList)
        assert actual.keys() == expected.keys()
        np.testing.assert_array_equal(actual[1].sampled_coordinates(), expected[1].sampled_coordinates())
        for column in expected.keys():
            np.testing.assert_array_equal(actual[column], expected[column])
        assert actual["intens"].units == expected["intens"].units
