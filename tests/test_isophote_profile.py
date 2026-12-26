"""Typed isophote profiles retain geometry, samples, units and offline display."""

import numpy as np
import pytest
from native_helpers import require_native
from pynbody.array import SimArray

from pynbodyext.imaging.image import ImageData


@pytest.fixture
def profile():
    require_native()
    y, x = np.indices((91, 121)) - np.array([45, 60])[:, None, None]
    pixels = 40 * np.exp(-np.hypot(x, y / 0.75) / 20)
    image = ImageData(pixels)
    return image.fit_isophotes([8, 16, 22, 31, 90], sma0=16, eps=0.25)


def test_sequence_and_column_contract(profile):
    from pynbodyext.imaging.image import Isophote, IsophoteList

    assert isinstance(profile, IsophoteList) and not isinstance(profile, dict)
    assert len(profile) == 5 and all(isinstance(item, Isophote) for item in profile)
    assert [r.sma for r in profile] == [8, 16, 22, 31, 90]
    assert isinstance(profile[1:3], IsophoteList)
    assert profile[-1].sma == 90 and not profile[-1].valid
    assert profile[profile.valid].get_closest(30.8).sma == 31
    assert profile.get_closest(18).sma == 16
    assert profile[2].n_iter == profile["niter"][2]
    assert profile[2].intensity == profile["intens"][2]
    for alias, name in (
        ("a_4", "a4"),
        ("a_3_err", "a3_err"),
        ("b_4", "b4"),
        ("b_3", "b3"),
        ("gradient_err", "grad_error"),
        ("n_data", "ndata"),
        ("ellipticity", "eps"),
        ("gradient_rel_err", "grad_r_error"),
        ("intensity_err", "int_err"),
    ):
        np.testing.assert_array_equal(getattr(profile, alias), profile[name])
        np.testing.assert_equal(getattr(profile[1], alias), profile[name][1])
    assert profile.n_iter.dtype.kind in "iu"
    assert set(profile.to_dict()) == set(profile.keys())
    for column in profile.keys():
        np.testing.assert_array_equal(profile[1:3][column], profile[column][1:3])
    assert len(profile[1:1]) == 0
    with pytest.raises(ValueError):
        profile[:0].get_closest(1)
    with pytest.raises(IndexError):
        _ = profile[5]
    with pytest.raises(KeyError):
        _ = profile["wrong"]


def test_geometry_samples_masks_and_apertures():
    require_native()
    y, x = np.indices((61, 81)) - np.array([30, 40])[:, None, None]
    pixels = 100 - np.hypot(x, y)
    mask = np.ones_like(x, dtype=bool)
    mask[27:35, 48:55] = False
    pixels[34, 40] = np.nan
    image = ImageData(SimArray(pixels, "Msol"), extent=(-40.5, 40.5, -30500, 30500), x_units="kpc", y_units="pc")
    params = {"fix_pa": True, "fix_eps": True, "fix_center": True, "mask": mask, "pa": 0.5, "eps": 0.3}
    fits = image.fit_isophotes([10.3, 15.3], **params)
    ring = fits[0]
    assert ring.valid and ring.stop_code == 4 and ring.n_flag > 0
    assert ring.sma.units == fits.sma.units
    assert ring.x0_err.units == fits.sma.units
    assert ring.tflux_e.units == image.units
    assert ring.intensity_err.units == image.units
    np.testing.assert_allclose(fits.get_closest(SimArray(15500, "pc")).sma, 15.3)
    c, s = np.cos(ring.pa), np.sin(ring.pa)
    for a, b in [ring.coordinates(n=101), ring.sampled_coordinates()]:
        assert a.units == b.units == fits.sma.units
        u, v = np.asarray(a), np.asarray(b)
        np.testing.assert_allclose(np.hypot(c * u + s * v, (c * v - s * u) / 0.7), 10.3)
    assert len(ring.sampled_coordinates()[0]) == ring.n_data
    assert len(ring.coordinates(n=101)[0]) == 101
    sx, sy = ring.sampled_coordinates()
    assert not np.any((sx > 8) & (np.abs(sy) < 2))
    for suffix, r in (("c", np.hypot(x, y)), ("e", np.hypot(c * x + s * y, (c * y - s * x) / 0.7))):
        keep = mask & np.isfinite(pixels) & (r <= 10.3)
        assert getattr(ring, "npix_" + suffix) == keep.sum()
        np.testing.assert_allclose(getattr(ring, "tflux_" + suffix), pixels[keep].sum())
    from matplotlib.figure import Figure

    ax = Figure().subplots()
    line = ring.plot(ax, n=101, color="red")
    assert line.axes is ax and line.get_color() == "red"
    np.testing.assert_allclose(line.get_xdata(), ring.coordinates(n=101)[0])
    np.testing.assert_allclose(line.get_ydata(), ring.coordinates(n=101)[1] * 1000)
    assert len(fits.plot(ax)) == 2
    from pynbodyext.calculate.store.codec import ValueCodec

    codec = ValueCodec(portable_only=True)
    saved = codec.decode(codec.encode(ring))
    assert saved.sma.units == ring.sma.units and saved.intensity.units == ring.intensity.units
    assert saved.sampled_coordinates()[1].units == fits.sma.units
    np.testing.assert_allclose(saved.plot(ax, n=101).get_ydata(), line.get_ydata())


def test_portable_row_profile_and_subset(profile):
    from matplotlib.figure import Figure

    from pynbodyext.calculate.store.codec import ValueCodec

    codec = ValueCodec(portable_only=True)
    assert len(profile.plot(Figure().subplots())) == profile.valid.sum()
    for source in (profile, profile[0], profile[profile.valid][::-1], profile[:0]):
        recovered = codec.decode(codec.encode(source))
        assert type(recovered) is type(source)
        for column in source.keys():
            np.testing.assert_array_equal(recovered[column], source[column])
        if hasattr(source, "sampled_coordinates"):
            np.testing.assert_array_equal(recovered.sampled_coordinates(), source.sampled_coordinates())
        else:
            for a, b in zip(recovered, source, strict=True):
                np.testing.assert_array_equal(a.sampled_coordinates(), b.sampled_coordinates())


def test_apertures_include_pixel_centres_on_the_boundary():
    require_native()
    y, x = np.mgrid[-20:21, -20:21]
    pixels = 1.0 + x**2 + 2 * y**2
    # (5, 12) lies on the circle, and (5, 6) on the ellipse with b/a = 1/2.
    # Dividing by 13 before squaring can place those centres just outside.
    radii = [13 - 1e-10, 13.0]
    fit = ImageData(pixels).fit_isophotes(radii, eps=0.5, fix_eps=True, fix_center=True, fix_pa=True)
    for ring in fit:
        circle = x**2 + y**2 <= ring.sma**2
        ellipse = x**2 + 4 * y**2 <= ring.sma**2
        assert ring.npix_c == circle.sum()
        assert ring.npix_e == ellipse.sum()
        assert ring.tflux_c == pixels[circle].sum()
        assert ring.tflux_e == pixels[ellipse].sum()
