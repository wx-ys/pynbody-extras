"""Record the peak memory of a single benchmark subprocess."""

import sys


def peak_mib():
    """Read the process high-water mark, including native allocations and imports."""
    if sys.platform != "win32":
        import resource

        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return peak / (2**20 if sys.platform == "darwin" else 1024)

    import ctypes as ct
    from ctypes.wintypes import BOOL, DWORD, HANDLE

    class Counters(ct.Structure):
        # PROCESS_MEMORY_COUNTERS contains eight SIZE_T fields after two DWORDs.
        _fields_ = [("cb", DWORD), ("faults", DWORD), ("peak", ct.c_size_t), ("other", ct.c_size_t * 7)]

    current = ct.WinDLL("kernel32", use_last_error=True).GetCurrentProcess
    current.argtypes, current.restype = [], HANDLE
    info = ct.WinDLL("psapi", use_last_error=True).GetProcessMemoryInfo
    info.argtypes, info.restype = [HANDLE, ct.POINTER(Counters), DWORD], BOOL
    data = Counters(ct.sizeof(Counters))
    if not info(current(), ct.byref(data), data.cb):
        raise ct.WinError(ct.get_last_error())
    return data.peak / 2**20
