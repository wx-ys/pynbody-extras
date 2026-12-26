"""Availability checks and fixtures for the compiled extension."""

import pytest

from pynbodyext.util import deps


def require_native() -> None:
    """Skip an unbuilt extension and surface loader errors from an installed one."""
    error = deps.native_import_error()
    if isinstance(error, ModuleNotFoundError) and error.name == deps.NATIVE_MODULE:
        pytest.skip(f"needs the compiled {deps.NATIVE_MODULE} extension", allow_module_level=True)
    if error is not None:
        raise error


@pytest.fixture(name="scatter")
def scatter_pairs():
    """Resolve native SPH pair construction only for tests that need it."""
    require_native()
    from pynbodyext import _native

    return _native.scatter_pairs


@pytest.fixture(name="native")
def native_module():
    require_native()
    from pynbodyext import _native

    return _native


@pytest.fixture(scope="module", name="device")
def webgpu_device():
    pytest.importorskip("wgpu")
    from wgpu.utils import get_default_device

    try:
        return get_default_device()
    except RuntimeError as exc:
        pytest.skip(f"No WebGPU adapter: {exc}")


def record_volume_calls(monkeypatch, *names):
    """Collect successful native executions, optionally limited to selected kernels."""
    from pynbodyext.imaging.volume import transfer

    native = transfer._volume_kernel
    calls = []

    def checked(name):
        kernel = native(name)
        if names and name not in names:
            return kernel
        assert kernel is not None

        def call(*args, **kwargs):
            result = kernel(*args, **kwargs)
            assert result is not None
            calls.append(name)
            return result

        return call

    monkeypatch.setattr(transfer, "_volume_kernel", checked)
    return calls
