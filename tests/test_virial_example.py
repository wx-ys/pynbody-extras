"""Check the runnable tensor virial example, its units and sampling convergence."""

import numpy as np
import pytest


def test_virial_example_outputs_and_sampling_orders(tmp_path):
    from native_helpers import require_native

    require_native()
    from examples.tensor_virial import run

    output = tmp_path / "virial"
    run(output)
    assert (output / "tensor_virial.png").stat().st_size > 10000
    with np.load(output / "tensor_virial.npz", allow_pickle=False) as data:
        assert data["sources"].tolist() == ["star", "dm"]
        np.testing.assert_allclose(data["star_W"] + data["dm_W"], data["total_W"])
        np.testing.assert_allclose(data["gas_tensors"].sum(axis=0), 0, atol=1e-12)
        assert {"advection", "pressure_surface", "magnetic_surface", "flux_term"} <= set(data["gas_terms"])
        assert data["energy_unit"].item() == "Msol km^2 s^-2"
        assert np.all(data["valid"][1:-1]) and not data["valid"][0]
        err = data["relative_error"]
        # Halve the interval for the same rotating figure.
        np.testing.assert_allclose(err[:, -3] / err[:, -1], [4, 16], rtol=0.01)
        assert err[1, -1] < 5e-7
    with pytest.raises(FileExistsError):
        run(output)
