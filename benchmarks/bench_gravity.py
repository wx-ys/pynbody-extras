"""Time octree construction and gravitational potentials on the Gadget test halo."""

import os
import pathlib
import time

import numpy as np
import pynbody
import pynbody.test_utils

from pynbodyext.gravity import Gravity

_REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent

testdata_dir = _REPO_ROOT / "testdata" / "gadget3" / "data" / "subhalos_103" / "subhalo_103"


def _ensure_testdata_in_repo_root():
    """
    ASV may run benchmarks from a temp working directory.
    Ensure pynbody testdata is prepared under the repo root (./testdata).
    """
    old_cwd = os.getcwd()
    try:
        os.chdir(_REPO_ROOT)
        pynbody.test_utils.ensure_test_data_available("gadget", "arepo")
    finally:
        os.chdir(old_cwd)


def _load_pos_mass():
    """Load the first halo once for all four ASV benchmarks."""
    try:
        _ensure_testdata_in_repo_root()

        if not testdata_dir.parent.exists():
            raise FileNotFoundError(
                f"Testdata path does not exist: {testdata_dir}\n"
                f"Repo root: {_REPO_ROOT}\n"
                f"Current cwd: {os.getcwd()}\n"
                "Hint: run from repo root:\n"
                "  python -c \"import pynbody.test_utils as t; t.ensure_test_data_available('gadget','arepo')\""
            )

        data = pynbody.load(str(testdata_dir)).halos()[0].load_copy()
        pos = np.asarray(data["pos"], dtype=np.float64, order="C")
        mass = np.asarray(data["mass"], dtype=np.float64, order="C")

        return pos, mass

    except Exception as exc:
        raise RuntimeError("Failed to load pynbody testdata for ASV benchmark") from exc


class TimeGravityRealBaseData:
    """Share the first halo and solver construction between gravity benchmarks."""

    pos, mass = _load_pos_mass()

    def _gravity(self, *, softening=None, kernel=None, leaf_capacity=8, multipole_order=0):
        return Gravity(self.pos, self.mass, softening=softening, kernel=kernel, leaf_capacity=leaf_capacity, multipole_order=multipole_order)

    def _construct_tree(self, **kwargs):
        _ = self._gravity(**kwargs).tree

    def _construct_and_tree_potentials(self, theta=0.7, *, softening=None, kernel=None, leaf_capacity=8, multipole_order=0):
        options = dict(kernel=kernel, leaf_capacity=leaf_capacity, multipole_order=multipole_order)
        self._gravity(softening=softening, **options).tree_potentials(theta=theta, **options)


class TimeTreeConstruct(TimeGravityRealBaseData):
    """Vary leaf capacity, softening and multipole order during tree construction."""

    params = [
        [8, 32, 128],  # leaf_capacity
        [None, 0.288],  # softening
        [0, 3, 5],  # multipole order
    ]
    param_names = ["leaf_capacity", "softening", "multipole_order"]

    def time_construct_tree(self, leaf_capacity, softening, multipole_order):
        self._construct_tree(
            leaf_capacity=leaf_capacity, softening=softening, kernel=1, multipole_order=multipole_order
        )


class TimeTreeGravityTheta(TimeGravityRealBaseData):
    """Measure potentials at different opening angles."""

    params = [0.5, 0.7, 1.0]
    param_names = ["theta"]

    def time_construct_and_tree_potentials(self, theta):
        self._construct_and_tree_potentials(theta=theta)


class TimeTreeGravityOrder(TimeGravityRealBaseData):
    """Measure potentials at different multipole orders."""

    params = [2, 3, 4, 5]
    param_names = ["multipole_order"]

    def time_construct_and_tree_potentials(self, multipole_order):
        self._construct_and_tree_potentials(multipole_order=multipole_order)


class TimeTreeGravityFull(TimeGravityRealBaseData):
    """Measure potentials with fixed softening and a spline kernel."""

    def time_construct_and_tree_potentials(self):
        self._construct_and_tree_potentials(theta=0.7, softening=0.001, kernel=1, multipole_order=3)


def main():
    bench = TimeTreeGravityFull()
    n_repeat = 10
    t0 = time.perf_counter()
    for _ in range(n_repeat):
        bench.time_construct_and_tree_potentials()
    t1 = time.perf_counter()

    print(f"N={len(bench.pos)} repeat={n_repeat} avg={(t1 - t0) / n_repeat:.6f}s")


if __name__ == "__main__":
    main()
