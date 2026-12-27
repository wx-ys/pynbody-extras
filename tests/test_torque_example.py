"""Physical checks on the runnable torque and transport example."""

import numpy as np
import pytest
from native_helpers import require_native

require_native()


def test_binary_has_reciprocal_torques_and_second_order_time_sampling():
    from examples.torque_budget import binary_budget

    coarse, supplied, exchange = binary_budget(1)
    fine, recorded, _ = binary_budget(8)
    assert exchange.conservation_expected
    assert exchange.projected[0, 1] < 0
    np.testing.assert_allclose(exchange.projected, -exchange.projected.T, atol=1e-9)
    change = float(coarse.delta[0, 2])
    assert change < 0
    assert float(coarse.residual[0, 2]) / change == pytest.approx(1 - np.pi / 4)
    h = np.pi / 16
    assert float(fine.cumulative().residual[-1, 2]) / change == pytest.approx(1 - (h / 2) / np.tan(h / 2))
    for budget in [supplied, recorded]:
        assert budget.valid.all()
        np.testing.assert_allclose(np.asarray(budget.residual) / abs(change), 0, atol=3e-15)
        np.testing.assert_allclose(budget.terms["gravity"], budget.impulses["gravity"])


def test_example_deposits_a_signed_map_and_reproducible_products(tmp_path):
    from examples.torque_budget import run

    root = tmp_path / "torques"
    run(root)
    with np.load(root / "torques.npz", allow_pickle=False) as values:
        pixels, rings = values["projected"], values["ring_torque"]
        assert pixels.ndim == 3 and pixels.shape[0] == 2
        assert pixels[0].min() < 0 < pixels[0].max()
        np.testing.assert_allclose(pixels.sum(axis=(1, 2)), rings.sum(axis=1), atol=1e-3)
        assert abs(rings[1]).max() < 1e-12 * abs(rings[0]).max()
        assert np.all(np.diff(values["errors"]) < 0)
    assert (root / "torque_budget.png").stat().st_size > 10000
    with pytest.raises(FileExistsError):
        run(root)
