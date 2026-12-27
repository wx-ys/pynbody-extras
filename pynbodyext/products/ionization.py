"""Explicit construction, file binding and sampling of chemical equilibrium tables."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from pynbodyext.kernels.ionization import (
    SPECIAL,
    axis_grid,
    check_channels,
    encode_fractions,
    pack_channels,
    sample_grid,
)
from pynbodyext.products._chunks import _names
from pynbodyext.products._equilibrium_files import file_digest, file_grid
from pynbodyext.util.arrays import scalar_in_units

__all__ = ["interpolate_ionization", "ionization_table", "load_ionization_table"]

_PUBLIC = {
    "hummels17": "Hummels et al. (2017), doi:10.3847/1538-4357/aa7e2d",
    "ps20": "Ploeckinger & Schaye (2020), doi:10.7910/DVN/GR3L5N",
}


def _validate(table: Mapping[str, Any]) -> None:
    """Check metadata without accessing a possibly detached external resource."""
    if not isinstance(table, Mapping) or table.get("format") not in ("inline", "custom", *_PUBLIC):
        raise ValueError("Use ionization_table or load_ionization_table.")
    required = {
        "source",
        "fields",
        "equilibrium",
        "shielded",
        "background",
        "rate_basis",
        "extra_units",
        "log_fields",
        "asinh_scale",
    }
    if missing := required - table.keys():
        raise ValueError(f"Missing equilibrium metadata {sorted(missing)}.")
    if not isinstance(table["source"], str) or not table["source"].strip():
        raise ValueError("The table must identify its source.")
    if table["equilibrium"] not in ("CIE", "PIE") or not isinstance(table["shielded"], bool):
        raise ValueError("Choose CIE or PIE and a boolean shielded flag.")
    uv = table["background"]
    if table["equilibrium"] == "CIE":
        if uv is not None or table["shielded"]:
            raise ValueError("A CIE table cannot specify an ionizing background or shielding.")
    elif not isinstance(uv, str) or not uv.strip():
        raise ValueError("A PIE table must identify its incident background or radiation model.")
    fields = tuple(table["fields"])
    check_channels(fields)
    if (scale := table["asinh_scale"]) is not None:
        if not isinstance(scale, float) or not np.finfo(float).tiny <= scale <= 1 or set(fields) <= SPECIAL:
            raise ValueError("asinh_scale requires a positive dimensionless scale up to one and a species channel.")
    if table["format"] == "ps20" and {"HI", "HII"} <= set(fields) and "H2" not in fields:
        raise ValueError("Select H2 together with HI and HII in the molecular model.")
    if table["rate_basis"] not in ("specific", "volume", "nH_squared", "ne_nH"):
        raise ValueError("Invalid rate_basis.")
    if table["rate_basis"] == "ne_nH" and "electron_abundance" not in fields:
        raise ValueError("ne_nH coefficients require electron_abundance.")
    if table["format"] in _PUBLIC and (
        table["source"] != _PUBLIC[table["format"]]
        or table["equilibrium"] != "PIE"
        or table["rate_basis"] != "nH_squared"
        or tuple(table["log_fields"]) != fields
        or table["extra_units"]
    ):
        raise ValueError("Published file conventions must match the selected format.")


def _inline_grid(table: Mapping[str, Any]) -> dict[str, Any]:
    """Validate detached mappings, including plain lists from a reconstructed recipe."""
    if "data" not in table or "axes" not in table:
        raise ValueError("Missing inline equilibrium grid.")
    data = np.asarray(table["data"])
    if data.ndim != len(table["axes"]) + 1 or data.shape[-1] != len(table["fields"]):
        raise ValueError("Invalid inline equilibrium table shape.")
    return ionization_table(
        dict(table["axes"]),
        {k: data[..., i] for i, k in enumerate(table["fields"])},
        **{
            k: table[k]
            for k in (
                "source",
                "equilibrium",
                "background",
                "shielded",
                "log_fields",
                "rate_basis",
                "extra_units",
                "asinh_scale",
            )
        },
    )


def ionization_table(
    axes: Mapping[str, Any],
    values: Mapping[str, Any],
    *,
    source: str,
    equilibrium: str,
    background: str | None = None,
    shielded: bool = False,
    log_fields: Sequence[str] = (),
    asinh_scale: float | None = None,
    rate_basis: str = "nH_squared",
    extra_units: Mapping[str, str] | None = None,
    path: str | Path | None = None,
) -> dict[str, Any]:
    """Build a portable equilibrium grid from explicit coordinates and ion or thermal channels.

    Parameters
    ----------
    axes : mapping
        Ordered, increasing numerical knots. Supply T (K) and optionally
        nH (cm^-3), Z (solar units), z (redshift) or extra axes. Prefix a
        name with log_ for base-ten logarithmic knots, e.g. log_nH.
    values : mapping
        One array per ion (e.g. OVI), H2 (fraction of H nuclei), electron_abundance
        (ne/nH), cooling or heating (positive magnitudes). Shapes follow axes in order.
        With path, give HDF5 dataset names in place of arrays.
    source : str
        Origin, version, chemical assumptions and reference for this grid.
    equilibrium : {"CIE", "PIE"}
        Collisional or photoionization equilibrium.
    background : str, optional
        Incident field identifier required for PIE.
    shielded : bool, default False
        Whether attenuation is already present.
    log_fields : sequence of str, optional
        Fields supplied and interpolated in log10 units. Other values are linear.
    asinh_scale : float, optional
        Interpolate species fractions as asinh(f / scale) instead. Supply the
        original knot values in the log_fields convention. The scale is a
        dimensionless transition between linear and logarithmic behavior.
        Electron and thermal channels retain their own interpolation.
    rate_basis : str, default "nH_squared"
        specific (erg/g/s), volume (erg/cm³/s), nH_squared or ne_nH (erg cm³/s).
    extra_units : mapping, optional
        Unit per additional physical coordinate, e.g. {"G": "1"} for a radiation scale.
    path : str or Path, optional
        Existing local HDF5 file containing one scalar dataset per requested channel.
        Supply the knots and units explicitly. The file is never modified.

    Returns
    -------
    dict
        Validated metadata and either an inline grid or a content-pinned reference.

    See Also
    --------
    load_ionization_table : Pin selected channels of a published file.
    interpolate_ionization : Evaluate a grid on physical coordinates.

    Notes
    -----
    Use numerical values in the declared conventions. Metal ion fractions
    refer to the gas-phase element. A complete H group must sum to unity.
    Inline arrays enter the full calculator signature. Use path for large grids.

    Examples
    --------
    >>> from pynbodyext.properties import ionization_table, interpolate_ionization
    >>> table = ionization_table({"log_T": [4, 6]}, {"OVI": [0.0, 0.2]}, source="illustration", equilibrium="CIE")
    >>> float(interpolate_ionization(table, T=1e5)["OVI"])
    0.1
    """
    if not isinstance(axes, Mapping) or not isinstance(values, Mapping) or any(not isinstance(k, str) for k in axes):
        raise ValueError("Supply named axes and channels.")
    extra = dict(extra_units or {})
    knots = axis_grid(dict(axes), extra)
    table: dict[str, Any] = {
        "format": "inline" if path is None else "custom",
        "axes": knots,
        "fields": tuple(values),
        "source": source,
        "log_fields": tuple(log_fields),
        "asinh_scale": None if asinh_scale is None else scalar_in_units(asinh_scale, None, "asinh_scale"),
        "equilibrium": equilibrium,
        "background": background,
        "shielded": shielded,
        "rate_basis": rate_basis,
        "extra_units": extra,
    }
    _validate(table)
    if path is None:
        table["data"] = pack_channels(tuple(len(a) for _, a in knots), dict(values), table["log_fields"])
    else:
        file = Path(path).expanduser().resolve(strict=True)
        table.update(datasets=_names(values.values()), path=str(file), sha256=file_digest(file))
        file_grid(table)
    return table


def load_ionization_table(
    path: str | Path,
    *,
    format: str,
    fields: Sequence[str],
    background: str,
    shielded: bool,
    redshift: float | None = None,
    asinh_scale: float | None = None,
) -> dict[str, Any]:
    """Bind selected equilibrium channels to a local published HDF5 file and its content digest.

    Parameters
    ----------
    path : str or Path
        Existing uncompressed file. Acquisition is explicit and external.
    format : {"hummels17", "ps20"}
        Element blocks indexed by ion stage, or temperature-dependent volume fractions.
    fields : sequence of str
        Ions such as HI or OVI. For ps20 also H2, electron_abundance, cooling and heating.
    background : str
        Published background and model label, including any local radiation.
    shielded : bool
        Declare the file's attenuation convention.
    redshift : float, optional
        Restrict the read to one exact plane or its bracketing pair.
        Evaluation still requires the physical redshift.
    asinh_scale : float, optional
        Interpolate species fractions as asinh(f / scale) in place of log10(f).
        This changes interpolation near small fractions. It never sets a floor.

    Returns
    -------
    dict
        Local path, SHA-256, physical conventions, knots and selected fields.
        The recipe omits large data arrays.

    See Also
    --------
    ionization_table : Construct a small custom grid.
    IonizationEquilibrium : Sample a table on gas particles.

    Notes
    -----
    Cite Hummels et al. (2017), Appendix B, and the adopted background, or
    Ploeckinger & Schaye (2020), Table 6. The first format stores log ion
    fractions on log_nH, z, log_T. The second uses z, log_T, log_Z, log_nH
    with an isolated metal-free plane, log volume fractions and separate
    primordial and metal log coefficients per nH². It requires gas-phase
    elemental abundances. No radiation correction is applied on top.
    Reads cache two selections per process. Never modify an input file in place.

    Examples
    --------
    With a local element table at path, inspect a single redshift.

    >>> from pynbodyext.properties import load_ionization_table
    >>> table = load_ionization_table(
    ...     path, format="hummels17", fields=("OVI",), background="HM12", shielded=False, redshift=0
    ... )
    >>> assert table["fields"] == ("OVI",) and len(table["sha256"]) == 64
    """
    if format not in _PUBLIC:
        raise ValueError(f"Unknown published table format {format!r}.")
    if redshift is not None:
        redshift = scalar_in_units(redshift, "1", "redshift")
    file = Path(path).expanduser().resolve(strict=True)
    recipe = {
        "format": format,
        "fields": tuple(fields),
        "source": _PUBLIC[format],
        "equilibrium": "PIE",
        "background": background,
        "shielded": shielded,
        "rate_basis": "nH_squared",
        "extra_units": {},
        "path": str(file),
        "redshift": redshift,
        "log_fields": tuple(fields),
        "asinh_scale": None if asinh_scale is None else scalar_in_units(asinh_scale, None, "asinh_scale"),
    }
    _validate(recipe)
    recipe["sha256"] = file_digest(file)
    axes, _, _, _ = file_grid(recipe)
    recipe["axes"] = tuple((key, axis.copy()) for key, axis in axes)
    return recipe


def interpolate_ionization(
    table: Mapping[str, Any], *, bounds: str = "raise", batch_size: int = 65536, **coordinates: Any
) -> dict[str, np.ndarray]:
    """Sample all selected ion and energy channels at broadcast physical coordinates.

    Parameters
    ----------
    table : mapping
        Local file reference or inline equilibrium grid.
    bounds : {"raise", "clip", "nan"}, default "raise"
        Reject outside coordinates, use nearest boundary coordinates, or return NaN.
    batch_size : int, default 65536
        Maximum points per interpolation batch.
    **coordinates : array-like
        Physical T in K, nH in cm^-3, z, Z in solar units, and any additional
        axes in the declared units. Omit the log_ prefix even for logarithmic axes.

    Returns
    -------
    dict
        Linear fractions and rate coefficients on the broadcast shape plus
        a boolean valid mask that is false at replaced or failed points.

    See Also
    --------
    ionization_table : Declare the axis, physical and logarithmic conventions.

    Notes
    -----
    Multilinear interpolation uses one set of weights for all channels.
    Joint hydrogen fractions are closed after interpolation. No extrapolation
    or renormalization of metal ions is performed. Nonphysical inputs fail.
    A failed published node of nonzero weight raises unless bounds is nan.

    Examples
    --------
    >>> from pynbodyext.properties import ionization_table, interpolate_ionization
    >>> t = ionization_table({"T": [10, 20]}, {"HI": [1, 0]}, source="test", equilibrium="CIE")
    >>> interpolate_ionization(t, T=[10, 15, 20])["HI"].tolist()
    [1.0, 0.5, 0.0]
    """
    _validate(table)
    if table["format"] == "inline":
        table = _inline_grid(table)
        axes, values, names, logs = table["axes"], table["data"], table["fields"], table["log_fields"]
        values = encode_fractions(values, names, logs, table["asinh_scale"])
    else:
        axes, values, names, logs = file_grid(table)
    sampled = sample_grid(
        axes,
        values,
        names,
        logs,
        table["extra_units"],
        coordinates,
        primordial=table["format"] == "ps20",
        asinh_scale=table["asinh_scale"],
        bounds=bounds,
        batch_size=batch_size,
    )
    return {k: sampled[k] for k in (*table["fields"], "valid")}
