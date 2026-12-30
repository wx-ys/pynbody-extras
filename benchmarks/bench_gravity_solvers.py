"""ASV measurements of fixed fields, independent of external simulation data."""

import numpy as np

from pynbodyext.gravity import Gravity, KernelKind


class TimePreparedGravity:
    """Separate a new source owner and preparation from repeated queries."""

    params = [["direct", "tree", "fmm", "ewald", "pm", "p3m", "treepm", "fmmpm"], [1024, 16384]]
    param_names = ["method", "particles"]
    number = 1
    repeat = 3

    def setup(self, method, particles):
        # ASV discovers the current benchmark suite against older revisions too.
        if not hasattr(Gravity, "prepare"):
            raise NotImplementedError("This revision predates prepared gravity fields.")
        from pynbodyext.kernels.gravity_options import MESH, PERIODIC

        rng = np.random.default_rng(58924)
        self.x = rng.random((particles, 3))
        self.m = rng.lognormal(0, 0.8, particles)
        self.m /= self.m.sum()
        self.points = rng.random((128, 3))
        self.options = {"method": method, "threads": 1}
        if method in PERIODIC:
            self.options.update(box_size=1.0)
        if method in MESH:
            self.options.update(mesh=64, assignment="pcs")
        self.h = None if method == "pm" else 0.002
        self.law = KernelKind.No if method == "pm" else KernelKind.Spline
        self.field = self._build()
        self.field.evaluate(self.points)

    def _build(self):
        return Gravity(self.x, self.m, self.h, self.law, multipole_order=5).prepare(theta=0.5, **self.options)

    def time_copy_and_prepare(self, method, particles):
        self._build()

    def time_cached_points(self, method, particles):
        self.field.evaluate(self.points)

    def time_cached_points_separate(self, method, particles):
        self.field.evaluate(self.points, quantities="potential")
        self.field.evaluate(self.points, quantities="acceleration")
