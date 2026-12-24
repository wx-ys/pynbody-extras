"""Check that a tabular projection never changes a unit or reveals a masked payload."""

import numpy as np
import pynbody
import pytest
from pynbody.array import SimArray
from test_database import write_snapshot

from pynbodyext import Database, StudyTable
from pynbodyext.calculate import LambdaProperty, PropertyBase, SampleTable
from pynbodyext.calculate.store.codec import ValueCodec
from pynbodyext.properties import ParamSum


def _mixed_masses():
    a, b = pynbody.new(dm=1), pynbody.new(dm=1)
    for sim, unit in zip((a, b), ("Msol", "kg"), strict=True):
        sim["mass"] = SimArray([1.0], unit)
        sim["mass"].units = unit
    return SampleTable({"M": ParamSum("mass")}).compute([a, b])


@pytest.mark.parametrize("projection", ["units", "column", "to_records", "to_dataframe"])
def test_sample_refuses_to_label_mixed_masses_with_first_unit(projection):
    if projection == "to_dataframe":
        pytest.importorskip("pandas")
    table = _mixed_masses()
    with pytest.raises(ValueError, match="mixed units"):
        getattr(table, projection)(*(["M"] if projection in ("units", "column") else []))


def test_sample_converts_each_row_before_scalar_projection():
    table = _mixed_masses()
    expected = [1.0, float(SimArray(1.0, "kg").in_units("Msol"))]
    np.testing.assert_allclose(table.column("M", units="Msol"), expected)
    records = table.to_records(identity=True, units={"M": "Msol"})
    np.testing.assert_allclose([row["M"] for row in records], expected)
    assert records[1]["identity"] == table.rows[1].identity
    assert str(table.rows[1]["M"].units) == "kg"
    with pytest.raises(ValueError, match="incompatible"):
        table.column("M", units="kpc")
    with pytest.raises(KeyError, match="unknown"):
        table.to_records(units={"other": "kg"})
    table.rows[1].values["M"] = 1.0
    with pytest.raises(ValueError, match="unitless"):
        table.column("M", units="Msol")


def test_sample_dataframe_converts_and_describes_target_unit():
    pytest.importorskip("pandas")
    table = _mixed_masses()
    frame = table.to_dataframe(units={"M": "kg"})
    np.testing.assert_allclose(frame["M"], table.column("M", units="kg"))
    assert frame.attrs["pynbodyext"]["columns"]["M"]["units"] == "kg"


def test_sample_preserves_masked_singletons_without_erasing_their_units():
    sample = SampleTable({"M": LambdaProperty(lambda sim: np.ma.array(SimArray([17.0], "kg"), mask=True))})
    sample.add(pynbody.new(1))
    assert np.isnan(sample.column("M")[0])
    assert sample.to_records()[0]["M"] is None
    assert sample.units("M") == "kg"
    assert np.isnan(sample.column("M", units="Msol")[0])
    assert sample.missing() == []
    pytest.importorskip("pandas")
    assert sample.to_dataframe()["M"].isna().all()


def test_sample_detects_distinct_scales_with_the_same_display_string():
    table = _mixed_masses()
    for row, scale in zip(table, ("1.0001", "1.0002"), strict=True):
        row.values["M"] = SimArray(1.0, f"{scale} kg")
    with pytest.raises(ValueError, match="mixed units"):
        table.column("M")
    np.testing.assert_allclose(table.column("M", units="kg"), [1.0001, 1.0002])


def test_sample_promotes_small_floats_before_unit_conversion():
    table = _mixed_masses()
    table.rows[0].values["M"] = SimArray(np.float32(1e10), "Msol")
    expected = float(SimArray(1e10, "Msol").in_units("kg"))
    assert table.column("M", units="kg")[0] == pytest.approx(expected)


def test_sample_does_not_project_masked_constants_as_measured_zero():
    sample = SampleTable({"M": LambdaProperty(lambda sim: np.ma.masked)})
    a, b = pynbody.new(1), pynbody.new(1)
    sample.add(a)
    sample.add(b).values["M"] = SimArray(0.0, "Msol")
    values = sample.column("M", units="kg")
    assert np.isnan(values[0]) and values[1] == 0.0


@PropertyBase.dataclass
class _Measurement(PropertyBase):
    variant: str

    def calculate(self, sim, params=None):
        if self.variant == "unitless":
            return np.ma.array(17.0, mask=True)
        if self.variant == "singleton":
            return np.ma.masked
        if self.variant == "nan":
            return np.nan
        value = SimArray(3.0, "kpc")
        return np.ma.array(value, mask=self.variant == "masked", fill_value=-1.0)


def test_study_preserves_masked_success_in_run_collect_and_portable_tables(tmp_path):
    sim = write_snapshot(tmp_path / "snap")
    with Database(tmp_path / "db") as db:
        obj = db.register(sim, simulation="box", snapshot="1")
        study = db.study(
            objects=[obj], calculations={k: _Measurement(k) for k in ("unitless", "singleton", "masked", "valid", "nan")}
        )
        table = study.run()
        table.save(tmp_path / "table.json")
        for view in (table, study.collect(), StudyTable.load(tmp_path / "table.json")):
            assert view.column("unitless").mask.tolist() == [True]
            assert view.column("singleton").mask.tolist() == [True]
            assert view.column("masked", units="pc").mask.tolist() == [True]
            assert str(view.column("masked").units) == "kpc"
            np.testing.assert_allclose(view.column("valid", units="pc"), [3000.0])
            nan = view.column("nan")
            assert np.isnan(nan[0]) and not nan.mask[0]
            cell = view.cell(obj, "masked")
            assert cell.has_value and cell.ref == table.cell(obj, "masked").ref
            changed = cell.value
            changed.fill_value = 10.0
            changed.mask = False
            assert np.ma.is_masked(cell.value) and cell.value.fill_value == -1.0
        pytest.importorskip("pandas")
        for units in (None, {"masked": "pc", "valid": "pc"}):
            frame = table.to_dataframe(units=units)
            assert frame["masked"].isna().all() and frame["unitless"].isna().all()
            assert frame["masked.status"].iloc[0] == "succeeded"
            assert frame["masked.ref"].iloc[0] == table.cell(obj, "masked").ref
            assert frame.attrs["pynbodyext"]["units"]["masked"] == ("pc" if units else "kpc")


def test_read_only_masked_singleton_uses_portable_masked_array_schema():
    codec = ValueCodec(portable_only=True)
    payload = codec.encode(np.ma.masked)
    assert payload["__kind"] == "masked_array_v1"
    assert np.ma.is_masked(codec.decode(payload))


def test_projected_study_columns_keep_top_level_units_through_portable_codec(tmp_path):
    sim = write_snapshot(tmp_path / "snap")
    with Database(tmp_path / "db") as db:
        obj = db.register(sim, simulation="box", snapshot="1")
        study = db.study(objects=[obj], calculations={k: _Measurement(k) for k in ("masked", "valid")})
        table = study.run()
    codec = ValueCodec(portable_only=True)
    for label in ("masked", "valid"):
        column = table.column(label, units="1.00012345 pc")
        restored = codec.decode(codec.encode(column))
        np.testing.assert_array_equal(restored.mask, column.mask)
        np.testing.assert_array_equal(restored.data, column.data)
        assert restored.units.ratio("pc") == pytest.approx(1.00012345, rel=1e-14)


def test_masked_array_without_top_level_units_keeps_legacy_layout():
    codec = ValueCodec(portable_only=True)
    for data in ([1, 2], SimArray([1, 2], "kg")):
        value = np.ma.array(data, mask=[False, True], fill_value=-1, hard_mask=True)
        payload = codec.encode(value)
        assert set(payload) == {"__kind", "data", "mask", "fill", "hard"}
        restored = codec.decode(payload)
        assert restored.hardmask and restored.fill_value == -1
        assert getattr(restored.data, "units", None) == getattr(data, "units", None)
        assert codec.encode(restored) == payload
