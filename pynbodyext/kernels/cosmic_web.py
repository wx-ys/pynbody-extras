"""Periodic potential Hessians, peculiar velocity shear and symmetric tensor invariants."""

from collections.abc import Iterator
from itertools import combinations_with_replacement

import numpy as np

_PAIRS = tuple(combinations_with_replacement(range(3), 2))
_BLOCK = 65536


def _frequencies(
    shape: tuple[int, ...], steps: np.ndarray, axes: tuple[str, ...]
) -> tuple[tuple[np.ndarray, ...], tuple[np.ndarray, ...]]:
    """Return sparse wavevectors and odd-derivative factors in physical xyz order."""
    freq = [2 * np.pi * np.fft.fftfreq(n, d=dx) for n, dx in zip(shape, steps, strict=True)]
    freq[-1] = 2 * np.pi * np.fft.rfftfreq(shape[-1], d=steps[-1])
    wave = np.ix_(*(k.copy() for k in freq))
    # The +/- Nyquist samples coincide. Average the two signs independently
    # for each axis. An odd power vanishes, but the diagonal k_i² survives.
    for k, n in zip(freq, shape, strict=True):
        if n % 2 == 0:
            k[n // 2] = 0
    odd = np.ix_(*freq)
    order = [axes.index(name) for name in "xyz"]
    return tuple(wave[i] for i in order), tuple(odd[i] for i in order)


def _components(
    data: np.ndarray, steps: np.ndarray, axes: tuple[str, ...], smoothing: float, hubble_kpc: float | None
) -> Iterator[np.ndarray]:
    """Generate six real fields, sharing the source transform and Gaussian window."""
    shape = data.shape[:3]
    wave, odd = _frequencies(shape, steps, axes)
    k2 = sum(k * k for k in wave)
    window = np.exp(-0.5 * smoothing**2 * k2)
    if hubble_kpc is None:
        # The common mass scale cancels. Rescale first to avoid overflow in the mean.
        contrast = data / data.max()
        contrast /= contrast.mean()
        contrast -= 1
        potential = np.fft.rfftn(contrast)
        # Without smoothing the trace is known exactly in real space. Recover
        # T_zz from it instead of accumulating FFT leakage from distant peaks
        # into 1 + trace in a vacuum. This also saves one inverse transform.
        residual = contrast if smoothing == 0 else None
        del contrast
        # The potential and second derivative both contribute a minus sign.
        k2[0, 0, 0] = np.inf
        potential *= window / k2
        del window, k2
        for i, j in _PAIRS:
            if residual is not None and i == j == 2:
                yield residual
                return
            factor = wave[i] ** 2 if i == j else odd[i] * odd[j]
            component = np.fft.irfftn(potential * factor, s=shape, axes=(0, 1, 2))
            if residual is not None and i == j:
                residual -= component
            yield component
    else:
        del k2
        velocity = []
        for i in range(3):
            # Remove the constant before transforming to retain small velocity differences.
            mode = np.fft.rfftn(data[..., i] - data[0, 0, 0, i])
            mode *= window
            velocity.append(mode)
        del window
        for i, j in _PAIRS:
            shear = odd[j] * velocity[i]
            if i != j:
                shear += odd[i] * velocity[j]
                shear *= 0.5
            shear *= -1j / hubble_kpc
            yield np.fft.irfftn(shear, s=shape, axes=(0, 1, 2))


def _web(
    data: np.ndarray,
    steps: np.ndarray,
    axes: tuple[str, ...],
    smoothing: float,
    threshold: float,
    *,
    hubble_kpc: float | None,
    return_tensor: bool,
    return_eigenvectors: bool,
) -> dict[str, np.ndarray]:
    """Diagonalize symmetric tensors in blocks and count strictly supercritical axes."""
    shape = data.shape[:3]
    size = int(np.prod(shape))
    result = {}
    # Store only independent components unless the caller wants the full tensor.
    fields = _components(data, steps, axes, smoothing, hubble_kpc)
    if return_tensor:
        tensor = np.empty((*shape, 3, 3))
        for (i, j), field in zip(_PAIRS, fields, strict=True):
            tensor[..., i, j] = tensor[..., j, i] = field
        result["tensor"] = tensor
        matrices = tensor.reshape(size, 3, 3)
    else:
        packed = np.empty((6, size))
        for values, field in zip(packed, fields, strict=True):
            values.reshape(shape)[:] = field
        matrices = np.empty((min(_BLOCK, size), 3, 3))
    del field
    eigenvalues = np.empty((size, 3))
    if return_eigenvectors:
        vectors = np.empty((size, 3, 3))
        result["eigenvectors"] = vectors.reshape(*shape, 3, 3)
    for start in range(0, size, _BLOCK):
        block = slice(start, min(size, start + _BLOCK))
        if return_tensor:
            batch = matrices[block]
        else:
            batch = matrices[: block.stop - start]
            for (i, j), values in zip(_PAIRS, packed, strict=True):
                batch[:, j, i] = values[block]  # eigh reads the lower triangle.
        if return_eigenvectors:
            eig, basis = np.linalg.eigh(batch)
            vectors[block] = basis[..., ::-1]
        else:
            eig = np.linalg.eigvalsh(batch)
        eigenvalues[block] = eig[:, ::-1]
    high = eigenvalues.max()
    low = eigenvalues.min()
    if not np.isfinite([low, high]).all():
        raise ValueError("The tensor has non-finite eigenvalues.")
    # A zero threshold can otherwise turn FFT leakage in the two null
    # directions of a single plane wave into extra compressive dimensions.
    resolution = 16 * np.finfo(float).eps * max(high, -low)
    labels = np.empty(size, dtype=np.uint8)
    for start in range(0, size, _BLOCK):
        local = eigenvalues[start : start + _BLOCK]
        local[np.abs(local) <= resolution] = 0.0
        labels[start : start + _BLOCK] = (local > threshold).sum(axis=-1, dtype=np.uint8)
    result["eigenvalues"] = eigenvalues.reshape(*shape, 3)
    result["web_type"] = labels.reshape(shape)
    return result


def _tidal_invariants(eigenvalues: np.ndarray) -> dict[str, np.ndarray]:
    """Compute the trace, squared tidal shear and anisotropy without another FFT."""
    a, b, c = np.moveaxis(eigenvalues, -1, 0)
    # Form q before its square. Tiny q can remain significant for alpha
    # when q² underflows, and the sum before halving can overflow even for finite q².
    try:
        with np.errstate(over="raise", invalid="raise"):
            delta = a + b + c
            q = np.hypot(np.hypot(a - b, b - c), c - a) / np.sqrt(2)
            q2 = q * q
    except FloatingPointError as exc:
        raise ValueError("Tidal invariants exceed the finite float64 range.") from exc
    # In a vacuum the eigensolver can leave a tiny positive residual in 1 + trace.
    floor = 32 * np.finfo(float).eps * (1 + abs(a) + abs(b) + abs(c))
    density = 1 + delta
    alpha = np.divide(q, density, out=np.full_like(delta, np.nan), where=density > floor)
    return {"delta": delta, "q2": q2, "alpha": alpha}
