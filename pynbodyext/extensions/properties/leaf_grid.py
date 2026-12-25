"""Face-connected adaptive Cartesian leaf fields in physical coordinates."""

from collections.abc import Sequence
from typing import Any

import numpy as np
from pynbody.array import SimArray
from pynbody.snapshot import SimSnap

from pynbodyext.calculate.nodes.properties import PropertyBase
from pynbodyext.calculate.params.fields import Param
from pynbodyext.extensions._shared.parameters import _freeze
from pynbodyext.kernels.grids import _accumulate, _mean, _scale
from pynbodyext.kernels.leaf_grid import _RESERVED, _build, _faces, _pairs
from pynbodyext.util._integers import check_integer
from pynbodyext.util._particle_fields import _read
from pynbodyext.util.rays import _point

__all__ = ["LeafGrid"]


@PropertyBase.dataclass
class LeafGrid(PropertyBase[dict[str, Any]]):
    """Deposit particles on a sparse octree spanning lower to upper in kpc.

    Parameters
    ----------
    lower, upper : array-like
        Opposite xyz corners in physical kpc.
    max_particles : int, default 32
        Refine cells exceeding this count until the depth limit.
    max_depth : int, default 8
        Maximum subdivision level, starting with root level zero.
    min_depth : int, default 0
        Refine all cells through this level.
    max_leaves : int, default 1000000
        Safety limit on the number of terminal cells.
    fields : sequence of str, optional
        Additional particle fields to average with mass weights.
    periodic : bool, default False
        Wrap positions into the root box.
    method : {"ngp", "sph"}
        Use geometric assignment (default) or normalized SPH deposits.
    smooth_field : str, default "smooth"
        SPH smoothing length h in position-compatible units.

    Returns
    -------
    dict
        .run(sim).value contains tree links and per-leaf geometry, mass (Msol),
        volume (kpc³), density and optional mass-weighted fields.

    See Also
    --------
    leaf_sample : Locate points in the same octree without loading particles.

    Notes
    -----
    Each internal node owns eight consecutive children in xyz C order.
    Node arrays parent, first_child and leaf_index use -1 for missing links.
    leaf_node maps leaf rows back to nodes. center, width, volume, level,
    count and all deposited quantities are leaf ordered. Each face_pairs
    row is oriented along positive face_axis, including periodic seams.
    face_area covers the shared patch. Empty leaves remain queryable.

    Refine to min_depth, then refine overfull leaves up to max_depth.
    A split assigns ties to the high side. The outer box includes the
    upper edge unless periodic. Nonperiodic exterior particles are ignored.
    count is geometric membership. mass and density are conservative NGP
    deposits or normalized center SPH deposits. Additional fields are mass
    weighted and undefined in zero-mass leaves. Filter or transform upstream.

    Examples
    --------
    Use two 1 Msol gas particles at (0.5, 0.5, 0.5) and (1.5, 0.5, 0.5) kpc.

    >>> import numpy as np
    >>> from pynbodyext.properties import LeafGrid
    >>> tree = LeafGrid([0] * 3, [2] * 3, max_particles=1)(gas)
    >>> np.testing.assert_allclose(tree["volume"].sum(), 8)
    >>> np.testing.assert_allclose(tree["mass"].sum(), 2)
    """

    signature_name = "pynbodyext.properties.LeafGrid"
    lower: Any = Param.static()
    upper: Any = Param.static()
    max_particles: int = Param.static(default=32, kw_only=True)
    max_depth: int = Param.static(default=8, kw_only=True)
    min_depth: int = Param.static(default=0, kw_only=True)
    max_leaves: int = Param.static(default=1_000_000, kw_only=True)
    fields: Sequence[str] = Param.static(default=(), kw_only=True)
    periodic: bool = Param.static(default=False, kw_only=True)
    method: str = Param.static(default="ngp", kw_only=True)
    smooth_field: str = Param.static(default="smooth", kw_only=True)

    def __post_init__(self) -> None:
        check_integer(self.max_particles, "max_particles")
        check_integer(self.max_depth, "max_depth", minimum=0)
        check_integer(self.min_depth, "min_depth", minimum=0)
        check_integer(self.max_leaves, "max_leaves")
        if self.min_depth > self.max_depth or self.min_depth > (int(self.max_leaves).bit_length() - 1) // 3:
            raise ValueError("Choose compatible min_depth, max_depth and max_leaves.")
        if not isinstance(self.periodic, bool) or self.method not in ("ngp", "sph"):
            raise ValueError("Supply boolean periodic and method 'ngp' or 'sph'.")
        if isinstance(self.fields, str) or any(
            not isinstance(k, str) or not k.strip() for k in (*self.fields, self.smooth_field)
        ):
            raise ValueError("Supply a sequence of field names.")
        if len(set(self.fields)) != len(self.fields) or _RESERVED.intersection(self.fields):
            raise ValueError("Choose distinct fields without shadowing leaf data.")
        lo, hi = _point(self.lower), _point(self.upper)
        if np.any(hi <= lo) or np.ma.is_masked(self.lower) or np.ma.is_masked(self.upper):
            raise ValueError("Upper bounds must exceed lower bounds.")
        _freeze(self, lower=lo, upper=hi, fields=tuple(self.fields))

    def calculate(self, sim: SimSnap, params: Any = None) -> dict[str, Any]:
        """Build an adaptive octree and deposit particle mass and requested fields on its leaves."""
        xyz, _ = _read(sim, "pos", "kpc")
        mass, _ = _read(sim, "mass", "Msol")
        if xyz.shape != (len(sim), 3) or mass.ndim != 1 or np.any(mass < 0):
            raise ValueError("Supply xyz positions and nonnegative particle masses.")
        tree = _build(
            xyz,
            lower=params.lower,
            upper=params.upper,
            periodic=params.periodic,
            method=params.method,
            min_depth=params.min_depth,
            max_depth=params.max_depth,
            max_particles=params.max_particles,
            max_leaves=params.max_leaves,
        )
        tree.update(_faces(tree))
        h = _read(sim, params.smooth_field, "kpc")[0] if params.method == "sph" else None
        # Concatenate components so all fields share one kernel search.
        columns = [mass]
        shapes = {}
        for key in params.fields:
            data, unit = _read(sim, key, None)
            shapes[key] = (data.shape[1:], unit)
            columns.append(_scale(data, mass).reshape(len(sim), int(np.prod(data.shape[1:]))))
        matrix = np.column_stack(columns)
        total, _ = _accumulate(matrix, _pairs(tree, xyz, h), len(tree["volume"]), None)
        tree["mass"] = SimArray(total[:, 0].copy(), "Msol")
        tree["density"] = tree["mass"] / tree["volume"]
        start = 1
        for key, (shape, unit) in shapes.items():
            stop = start + int(np.prod(shape))
            tree[key] = SimArray(_mean(total[:, start:stop], total[:, 0]).reshape(-1, *shape), unit)
            start = stop
        return tree
