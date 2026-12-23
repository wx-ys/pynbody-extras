"""The centre-sampling benchmark compares both optimized paths to the original one."""

import pytest
from native_helpers import require_native


@pytest.mark.parametrize("variant", ["scan", "index", "auto"])
def test_stage_counts_and_exact_reference(tmp_path, variant):
    require_native()
    from benchmarks.compare import sph_centre as bench

    snapshot, result = bench.synthetic("sparse", 256)
    keys = ("count", "mass.density", "temp.sum@mass")
    old, _ = bench.measure(result, keys, "scan", None)
    fields, counters = bench.measure(result, keys, variant, None)
    path = tmp_path / "reference.npz"
    bench.save(path, old)
    bench.compare(path, fields)
    assert counters["indexed"] == (variant != "scan")
    assert bool(counters["fused_slabs"]) == (variant == "auto")
    assert bool(counters["pairs"]) == (variant != "auto")
    assert counters["seconds"] > 0
    assert len(snapshot.gas) > 4096
    fields["count"][0, 0] += 1
    with pytest.raises(AssertionError):
        bench.compare(path, fields)
