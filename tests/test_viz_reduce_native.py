"""Exercise the native multiple-column reducer and its checked array boundary."""

import numpy as np
import pytest
from native_helpers import require_native


def test_native_moments_checked_inputs_and_replay():
    require_native()
    from pynbodyext import _native

    kernel = _native.observation_moments
    x, dl = np.array([1e17, 4, -1e17, 2]), np.ones(4)
    off, distance = np.array([0, 4], dtype=np.intp), np.array([4.0])
    columns = (("integral", x, None), ("coverage", x, None))
    data, replay = kernel(columns, dl, off, distance, True)
    assert data[1, 0] == 1.0
    np.testing.assert_array_equal(replay[:, 0], [True, False])
    for bad in ([1, 4], [0, 5], [0, 4, 4]):
        with pytest.raises(ValueError):
            kernel(columns, dl, np.array(bad, dtype=np.intp), distance, True)
    with pytest.raises(ValueError):
        kernel(columns, dl, np.array([0, 5, 4], dtype=np.intp), np.ones(2), False)
    for bad in (("mean", x[:3], None), ("mean", x, x[:2]), ("integral", x, x), ("bogus", x, None)):
        with pytest.raises(ValueError):
            kernel((bad,), dl, off, distance, False)
    for bad in (np.nan, np.inf, -1.0, 0.0):
        with pytest.raises(ValueError):
            kernel(columns, dl, off, np.array([bad]), True)
        with pytest.raises(ValueError):
            kernel(columns, np.full(4, bad), off, distance, True)


@pytest.mark.parametrize("cartesian", [False, True])
def test_native_borrows_strided_and_readonly_buffers(monkeypatch, cartesian):
    require_native()
    from pynbodyext import _native
    from pynbodyext.imaging.volume import transfer
    from pynbodyext.imaging.volume._reduce import reduce_projections

    rng = np.random.default_rng(17)
    rays = 1500
    offsets = np.r_[0, np.cumsum(rng.integers(0, 80, size=rays, dtype=np.intp), dtype=np.intp)]
    n = offsets[-1]
    fields = {"v": rng.normal(size=n).astype("f4")[::-1], "d": rng.uniform(size=2 * n)[::2]}
    fields["v"][::7] = np.nan
    fields["d"][::5] = np.inf
    fields["d"][::11] = 0.0
    fields["f"] = np.broadcast_to(3.0, (n,))
    for data in fields.values():
        data.flags.writeable = False
    specs = [
        ("density", "integral", "d", None),
        ("velocity", "mean", "v", "d"),
        ("finite", "coverage", "v", None),
        ("constant", "mean", "f", None),
    ]
    args = (fields, specs, rng.uniform(0.1, 1.0, size=n)[::-1], offsets, np.full(rays, 80.0))
    calls = []
    native = _native.observation_moments

    def probe(columns, *others):
        calls.append(len(columns))
        assert np.shares_memory(columns[1][1], fields["v"])
        assert np.shares_memory(columns[1][2], fields["d"])
        return native(columns, *others)

    monkeypatch.setattr(_native, "observation_moments", probe)
    result = reduce_projections(*args, cartesian=cartesian)
    assert calls == [len(specs)]
    monkeypatch.setattr(transfer, "_volume_kernel", lambda name: None)
    expected = reduce_projections(*args, cartesian=cartesian)
    np.testing.assert_allclose(result, expected, rtol=3e-13, atol=2e-14)
