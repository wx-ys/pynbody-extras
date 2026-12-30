"""Measure the change in process peak working set for one isolated native call on Windows."""

import ctypes
import hashlib
import sys
from ctypes import wintypes
from pathlib import Path

import numpy as np


class Counters(ctypes.Structure):
    # PROCESS_MEMORY_COUNTERS begins with two DWORDs and eight SIZE_T fields.
    _fields_ = [
        ("cb", wintypes.DWORD),
        ("faults", wintypes.DWORD),
        ("peak", ctypes.c_size_t),
        ("working_set", ctypes.c_size_t),
        ("other", ctypes.c_size_t * 6),
    ]


def peak():
    counters = Counters()
    size = counters.cb = ctypes.sizeof(counters)
    process = ctypes.windll.kernel32.GetCurrentProcess
    process.restype = wintypes.HANDLE
    read = ctypes.windll.psapi.GetProcessMemoryInfo
    read.argtypes = [wintypes.HANDLE, ctypes.POINTER(Counters), wintypes.DWORD]
    if not read(process(), ctypes.byref(counters), size):
        raise ctypes.WinError()
    return counters.peak


if __name__ == "__main__":
    sys.path.insert(0, str(Path.cwd()))
    from pynbodyext import _native

    assert Path(_native.__file__).resolve().parent == Path.cwd() / "pynbodyext"
    dtype = {"f4": np.float32, "f8": np.float64}[sys.argv[1]]
    rng = np.random.default_rng(49)
    positions = rng.random((1_000_000, 3), dtype=dtype)
    mass = rng.random(len(positions), dtype=dtype)
    point = np.ones((1, 3))
    _native.direct_accelerations_at_points_py(positions[:8], point, mass[:8], 1)
    before = peak()
    result = _native.direct_accelerations_at_points_py(positions, point, mass, 1)
    increase = peak() - before
    print(sys.argv[1], increase, hashlib.sha256(result.tobytes()).hexdigest())
