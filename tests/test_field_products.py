"""Round trips of common grids, uncertainty images, masks and celestial axes."""

import h5py
import numpy as np
import pytest
from pynbody import units
from pynbody.array import SimArray

from pynbodyext.properties import (
    read_fields,
    read_product,
    sky_coordinates,
    write_fields,
    write_fits,
    write_ppv,
    write_product,
)


@pytest.fixture
def ppv():
    a = np.arange(24.0).reshape(2, 3, 4)
    return {
        "x_axis": "z",
        "y_axis": "y",
        "los_axis": "x",
        "x_edges": SimArray([-500, 500, 1500], "pc"),
        "y_edges": SimArray([-3, -1, 1, 3], "kpc"),
        "velocity_edges": SimArray([-2000, -1000, 0, 1000, 2000], "m s^-1"),
        "systemic_velocity": SimArray(15.0, "km s^-1"),
        "cube": SimArray(a, "1.23456789 Msol"),
        "flow": SimArray(np.stack((a + 1, a + 2, a + 3), axis=-1), "km s^-1"),
        "periodic": True,
        "include_rightmost": (False, True, True),
    }


SKY = {"center": (0.0, 60.0), "angular_scale": "1 kpc arcsec^-1"}


@pytest.mark.parametrize("ext", ["fits", "h5"])
def test_ppv_fields_masks_uncertainties_and_sky(ppv, ext, tmp_path):
    path = tmp_path / ("maps." + ext)
    a = np.zeros((2, 3, 4), dtype=bool)
    a[1, 2, 0] = True
    v = np.zeros((*a.shape, 3), dtype=bool)
    v[1, 0, 0, 1] = True
    sigma = SimArray(np.full(v.shape, 2.0), "m s^-1")
    write_fields(
        ppv, path, fields=("cube", "flow"), masks={"cube": a, "flow": v}, uncertainties={"flow": sigma}, sky=SKY
    )
    result = read_fields(path)
    assert result["axes"] == ("z", "y", "velocity") and result["periodic"]
    assert result["los_axis"] == "x" and result["include_rightmost"] == (False, True, True)
    np.testing.assert_allclose(result["systemic_velocity"].in_units("m s^-1"), 15000)
    np.testing.assert_allclose(result["edges"][0].in_units("kpc"), [-0.5, 0.5, 1.5])
    np.testing.assert_allclose(result["velocity_edges"].in_units("km s^-1"), [-2, -1, 0, 1, 2])
    for key, mask in [("cube", a), ("flow", v)]:
        assert result[key].shape == mask.shape
        np.testing.assert_array_equal(result["masks"][key], mask)
        np.testing.assert_allclose(result[key].in_units(ppv[key].units), np.where(mask, np.nan, ppv[key]))
    np.testing.assert_allclose(result["uncertainties"]["flow"].in_units("km s^-1"), np.where(v, np.nan, 0.002))
    np.testing.assert_allclose(
        sky_coordinates(result, [[0, 1], [1, 1], [0, 2]]).in_units("deg"),
        [[0, 60], [360 - 2 / 3600, 60], [0, 60 + 2 / 3600]],
        rtol=0,
        atol=3e-9,
    )
    with pytest.raises(FileExistsError):
        write_fields(ppv, path, fields=("cube", "flow"))
    assert np.isfinite(ppv["cube"]).all()


def test_hdf5_partial_nonuniform_and_field_subset(ppv, tmp_path):
    ppv["velocity_edges"][-1] = 10000
    path = tmp_path / "a.h5"
    write_fields(ppv, path, fields=("flow", "cube"), chunks=(1, 1, 2), sky=SKY)
    region = (slice(1, 2), slice(None, 2), slice(1, None))
    out = read_fields(path, region, fields=("flow",))
    assert "cube" not in out and out["fields"] == ("flow",)
    np.testing.assert_allclose(out["flow"], ppv["flow"][region])
    np.testing.assert_allclose(out["velocity_edges"], [-1, 0, 1, 10])
    assert out["include_rightmost"] == (False, False, True)
    assert not out["periodic"]
    np.testing.assert_allclose(sky_coordinates(out, [0, 1]), sky_coordinates(read_fields(path), [1, 1]))
    np.testing.assert_array_equal(read_product(path, field="cube")["values"], ppv["cube"])
    with pytest.raises(ValueError, match="uniform"):
        write_fields(ppv, tmp_path / "a.fits", fields=("flow", "cube"))
    with h5py.File(path, "r+") as f:
        assert f["flow"].chunks == (1, 1, 2, 3)
        f.attrs["complete"] = False
    with pytest.raises(ValueError, match="Incomplete"):
        read_fields(path)


def test_fits_image_order_and_tangent_reference(ppv, tmp_path):
    path = tmp_path / "a.fits"
    write_fields(ppv, path, fields=("cube", "flow"), sky={**SKY, "origin": (1.0, 0.0)})
    raw = path.read_bytes()
    assert raw.count(b"XTENSION") == 3
    assert len(raw) % 2880 == 0
    cards = {}
    for i in range(0, len(raw), 80):
        card = raw[i : i + 80]
        if card.startswith(b"END "):
            break
        cards[card[:8].strip()] = card[10:].strip().strip(b"'").strip()
    assert cards[b"CTYPE1"] == b"RA---TAN" and cards[b"CTYPE2"] == b"DEC--TAN"
    assert cards[b"CNAME1A"] == b"z" and cards[b"CUNIT1A"] == b"kpc"
    assert float(cards[b"CRPIX1"]) == 2
    assert float(cards[b"CRPIX2"]) == 2
    assert float(cards[b"CDELT1"]) == pytest.approx(-1 / 3600)
    assert float(cards[b"CDELT2"]) == pytest.approx(2 / 3600)
    offset = (i + 80 + 2879) // 2880 * 2880
    data = np.frombuffer(raw, offset=offset, dtype=">f8", count=24).reshape(4, 3, 2)
    np.testing.assert_allclose(data, np.asarray(ppv["cube"]).T * 1.23456789)
    path.write_bytes(raw[:-1])
    with pytest.raises(ValueError):
        read_fields(path)


@pytest.mark.parametrize("ext", ["fits", "h5"])
def test_legacy_read_and_physical_only(tmp_path, ext):
    product = {
        "axes": ("x", "y"),
        "edges": ([0, 1, 2], [0, 1, 2, 3]),
        "B": SimArray(np.arange(6.0).reshape(2, 3), "g^1/2 cm^-1/2 s^-1"),
    }
    path = tmp_path / ("old." + ext)
    (write_fits if ext == "fits" else write_product)(product, path, field="B")
    loaded = read_fields(path)
    assert loaded["axes"] == ("x", "y")
    np.testing.assert_allclose(loaded["B"].in_units(product["B"].units), product["B"])
    with pytest.raises(ValueError):
        sky_coordinates(loaded, [0, 1])
    implicit = np.ma.array(np.ones((2, 3)), mask=product["B"] == 1)
    implicit.units = units.K
    saved = tmp_path / ("new." + ext)
    write_fields({**product, "T": implicit}, saved, fields=["T", "B"])
    loaded = read_fields(saved)
    np.testing.assert_allclose(loaded["T"].in_units("K"), implicit.filled(np.nan))
    np.testing.assert_array_equal(loaded["masks"]["T"], implicit.mask)


@pytest.mark.parametrize(
    "bad",
    [
        {"sky": {"center": (0, 99), "angular_scale": 1}},
        {"sky": {"center": (0, 0), "angular_scale": 0}},
        {"masks": {"cube": np.ones((2, 3, 4))}},
        {"masks": {"cube": np.ones((2, 3), bool)}},
        {"uncertainties": {"cube": SimArray(-np.ones((2, 3, 4)), "Msol")}},
        {"uncertainties": {"bad": np.ones((2, 3, 4))}},
    ],
)
def test_bad_inputs_before_file_creation(ppv, tmp_path, bad):
    path = tmp_path / "bad.fits"
    with pytest.raises(ValueError):
        write_fields(ppv, path, fields=("cube",), **bad)
    assert not path.exists()


@pytest.mark.parametrize("ext", ["h5", "fits"])
def test_implicit_vector_units_and_mask_never_change_inputs(tmp_path, ext):
    field = SimArray(np.arange(18).reshape((2, 3, 3)), "km s^-1")
    masked = np.ma.array(field, mask=field == 0)
    extra = np.zeros((2, 3), dtype=bool)
    extra[1, 2] = True
    path = tmp_path / ("masked." + ext)
    data = {"axes": ("x", "y"), "edges": ([0, 1, 2], [0, 1, 2, 3]), "v": masked}
    write_fields(data, path, fields=["v"], masks={"v": extra})
    np.testing.assert_array_equal(masked.mask, field == 0)
    out = read_fields(path)
    np.testing.assert_allclose(
        out["v"].in_units("m s^-1"), np.where((field == 0) | extra[..., None], np.nan, 1000 * field)
    )


def test_legacy_ppv_can_be_cropped_and_converted(ppv, tmp_path):
    original = tmp_path / "ppv.h5"
    clean = {k: v for k, v in ppv.items() if k not in ("periodic", "include_rightmost", "flow")}
    write_ppv(clean, original)
    cut = read_fields(original, (slice(None), slice(1, 3), slice(1, None)))
    path = tmp_path / "converted.fits"
    write_fields(cut, path, sky=SKY)
    result = read_fields(path)
    np.testing.assert_allclose(result["velocity_edges"].in_units("km s^-1"), [-1, 0, 1, 2])
    np.testing.assert_allclose(result["cube"].in_units(cut["cube"].units), cut["cube"])
    assert result["los_axis"] == "x"


def test_missing_complete_extension_and_incompatible_coordinates(ppv, tmp_path):
    path = tmp_path / "cut.fits"
    write_fields(ppv, path, fields=("flow", "cube"))
    raw = path.read_bytes()
    last = raw.rindex(b"XTENSION")
    path.write_bytes(raw[:last])
    with pytest.raises(ValueError, match="Incomplete"):
        read_fields(path)
    path.write_bytes(raw[:last] + raw[last:].replace(b"CTYPE1 ", b"CTYPE2A"))
    with pytest.raises(ValueError):
        read_fields(path)


def test_ppv_scale_is_lossless(ppv, tmp_path):
    path = tmp_path / "scale.h5"
    write_ppv({"cube": ppv["cube"]}, path)
    with h5py.File(path) as file:
        assert units.Unit(file["cube"].attrs["units"]).ratio("Msol") == pytest.approx(1.23456789, rel=1e-14)


@pytest.mark.parametrize("name", ["fields", "uncertainties", "masks"])
def test_legacy_field_name_cannot_overwrite_metadata(tmp_path, name):
    path = tmp_path / "single.h5"
    field = np.ones((1, 1))
    write_product(dict(axes=("x", "y"), edges=([0, 1], [0, 1]), **{name: field}), path, field=name)
    np.testing.assert_array_equal(read_product(path)["values"], field)
    with pytest.raises(ValueError, match="field names"):
        read_fields(path)


def test_field_uncertainty_conversion_promotes_before_scaling(tmp_path):
    grid = dict(axes=("x", "y"), edges=([0, 1], [0, 1]), distance=SimArray([[1.0]], "Mpc"))
    error = SimArray(np.array([[0.01]], dtype=np.float16), "pc")
    path = tmp_path / "distance.h5"
    write_fields(grid, path, fields=("distance",), uncertainties={"distance": error})
    measured = read_fields(path)["uncertainties"]["distance"]
    np.testing.assert_allclose(np.asarray(measured.in_units("pc")), np.asarray(error, dtype=float), atol=0)
    with pytest.raises(ValueError, match="nonnegative"):
        write_fields(grid, tmp_path / "negative.h5", fields=("distance",), uncertainties={"distance": -error})


@pytest.mark.parametrize("values", [[[SimArray(1.0, "K"), SimArray(2.0, "kg")]], [[1.0, np.ma.masked]]])
def test_column_cannot_drop_individual_units_or_masks(tmp_path, values):
    grid = dict(axes=("x", "y"), edges=([0, 1], [0, 1, 2]), T=values)
    with pytest.raises(ValueError, match="units|mask"):
        write_fields(grid, tmp_path / "bad.h5", fields=("T",))


@pytest.mark.parametrize("what", ["center", "edges"])
def test_sky_input_cannot_drop_per_entry_units(what):
    sky = {**SKY, "center": (0.0, 0.0)}
    grid = dict(axes=("x", "y"), edges=([-1, 1], [-1, 1]), sky=sky)
    if what == "center":
        sky["center"] = [SimArray(1.0, "rad"), SimArray(0.0, "rad")]
    else:
        grid["edges"] = ([SimArray(0.0, "pc"), SimArray(1000.0, "pc")], [-1, 1])
    with pytest.raises(ValueError, match="units"):
        sky_coordinates(grid, [0, 0])


@pytest.mark.parametrize("pixel", [[False, 1], [0, np.array(True)]])
def test_boolean_is_not_a_pixel_index(pixel):
    grid = dict(axes=("x", "y"), edges=([0, 1], [0, 1, 2]), sky=SKY)
    with pytest.raises(ValueError, match="integer pixel"):
        sky_coordinates(grid, pixel)
