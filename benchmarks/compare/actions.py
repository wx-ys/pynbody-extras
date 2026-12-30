"""Measure numerical error, coverage, in-orbit scatter and two-sided migration closure."""

import argparse
import json
from pathlib import Path
from time import perf_counter

from _comparison import load_source, timer


def reference_points(n, measure):
    """Compare the exact anomaly and two independently bracketed rules at fixed inputs."""
    import numpy as np

    from pynbodyext import properties as p

    rng = np.random.default_rng(709)
    model = p.isochrone_potential(1e11, 2)
    q = 5 * rng.normal(size=(n, 3))
    u = rng.normal(size=q.shape)
    escape = np.sqrt(-2 * np.asarray(model.potential(q)))
    u *= (escape * np.geomspace(0.001, 0.99, n) / np.linalg.norm(u, axis=1))[:, None]
    exact = measure("isochrone", lambda: p.orbital_actions(model, q, u))
    for order in (32, 64):
        result = measure(
            f"spherical_{order}", lambda order=order: p.orbital_actions(model, q, u, method="spherical", order=order)
        )
        scales = np.sum(np.abs(np.asarray(exact.actions)), axis=1)
        action = np.abs(np.asarray(result.actions) - np.asarray(exact.actions)) / scales[:, None]
        freq = np.abs(np.asarray(result.frequencies) / np.asarray(exact.frequencies) - 1)
        phase = np.abs(np.angle(np.exp(1j * (np.asarray(result.angles) - np.asarray(exact.angles)))))
        print(
            "order, accepted actions, all phases, max normalized action, frequency and phase errors",
            order,
            result.valid.sum(),
            result.angle_valid.all(1).sum(),
            np.nanmax(action),
            np.nanmax(freq),
            np.nanmax(phase),
        )
        if order == 64:
            assert result.valid.all() and np.nanmax(action) < 1e-8
            assert np.nanmax(freq) < 1e-5 and np.nanmax(phase) < 1e-5
    return q, u


def confocal_control(q, u, measure):
    """Compare exact divided differences with a field-only evaluation on the same oblate orbits."""
    import numpy as np

    from pynbodyext import properties as p

    focus = np.sqrt(8.0)
    core = p.isochrone_potential(8e10, 3, vertical_scale=1)
    outer = p.isochrone_potential(2e10, np.hypot(5, focus), vertical_scale=5)
    model = core + outer
    escape = np.sqrt(-2 * np.asarray(model.potential(q)))
    u = u * (escape * np.geomspace(0.001, 0.99, len(q)) / np.linalg.norm(u, axis=1))[:, None]
    field = model.compile()
    exact = measure("confocal", lambda: p.orbital_actions(model, q, u))
    generic = measure("field cuts", lambda: p.orbital_actions(field, q, u, method="staeckel", focal_length=focus))
    shared = exact.valid & generic.valid
    complete = shared & (exact.angle_valid & generic.angle_valid).all(axis=1)
    print(
        "Confocal control, points, exact, field, all shared angles",
        len(q),
        exact.valid.sum(),
        generic.valid.sum(),
        complete.sum(),
    )
    if not complete.any():
        return
    ref = np.asarray(exact.actions)[complete]
    norm = np.sum(abs(ref), axis=1)
    error = np.abs(np.asarray(generic.actions)[complete] - ref) / norm[:, None]
    frequency = np.abs(np.asarray(generic.frequencies)[complete] / np.asarray(exact.frequencies)[complete] - 1)
    phase = np.asarray(generic.angles)[complete] - np.asarray(exact.angles)[complete]
    print(
        "Max confocal differences in normalized action, frequency and angle",
        error.max(),
        frequency.max(),
        np.abs(np.angle(np.exp(1j * phase))).max(),
    )


def frozen_control(history, frames, opts):
    """Propagate matched initial conditions for the measured interval with zero azimuthal torque."""
    import numpy as np

    from pynbodyext import properties as p
    from pynbodyext.analysis.orbital_frame import basis

    step = history.intervals[-1]
    if step is None or not len(step.shared_ids):
        raise ValueError("The control requires a final adjacent pair with shared stars and no gap.")
    n = min(opts.control, len(step.shared_ids))
    idx = np.random.default_rng(4921).choice(len(step.shared_ids), n, replace=False)
    idx = idx[np.argsort(step.before.fixed.guiding_radius[step.i[idx]])]
    rows = step.i[idx]
    frame = frames[step.before.snapshot]
    rotation = basis(history.reference_axis) @ step.before.orientation
    q = np.asarray(frame.position.in_units("kpc"))[rows] @ rotation.T
    u = np.asarray(frame.velocity.in_units("km s^-1"))[rows] @ rotation.T
    dt = float(step.dt.in_units("Myr")) / opts.steps
    final, velocity = np.empty_like(q), np.empty_like(u)
    drift = np.empty(n)
    for j in range(0, n, 32):
        take = slice(j, j + 32)
        tr = history.reference.integrate(
            q[take],
            u[take],
            dt=dt,
            steps=opts.steps,
            stride=opts.steps,
            method="dop853",
            rtol=opts.rtol,
            atol=opts.atol,
        )
        final[take], velocity[take], drift[take] = tr.position[-1], tr.velocity[-1], tr.max_relative_error
    actions = p.orbital_actions(history.reference, final, velocity)
    guide = p.guiding_centre(history.reference, final, velocity, radii=history.radii)
    before = step.before.fixed
    names = ("radius", "guiding_radius", "lz", "jr", "jz")
    observed = np.stack([np.asarray(step.delta(k))[idx] for k in names])
    frozen = np.stack(
        [np.asarray(getattr(actions if k in ("jr", "jz") else guide, k)) - np.asarray(before[k])[rows] for k in names]
    )
    mass = np.asarray(step.mass_before)[idx]
    common = np.isfinite(frozen).all(axis=0) & np.isfinite(observed).all(axis=0) & (mass > 0)
    print(
        "Frozen control, matched, common support, Myr, maximum relative energy error",
        n,
        common.sum(),
        dt * opts.steps,
        drift.max(),
    )
    if common.any():
        for key, data, null in zip(names, observed, frozen, strict=True):
            rms = np.sqrt(np.average(np.stack((data, null))[:, common] ** 2, weights=mass[common], axis=1))
            print("Observed and frozen RMS", key, *rms)


def read_series(path, measure, opts):
    """Validate a local portable series without writing individual records."""
    import numpy as np

    from pynbodyext import properties as p
    from pynbodyext.analysis.orbital_frame import basis
    from pynbodyext.calculate import ValueCodec

    series = ValueCodec(portable_only=True).decode(json.loads(path.read_text("utf8")))
    frames = series["features"]
    end = max(s for s, f in frames.items() if f is not None)
    f = frames[end]
    model = f.potential.axisymmetric(f.axis)
    rot = basis(f.axis)
    if opts.control and len(frames) < 2:
        raise ValueError("Supply at least two measured epochs for the frozen control.")
    if len(frames) > 1:
        start = perf_counter()
        h = p.radial_migration(
            frames,
            reference=end,
            edges=series["edges"],
            times_gyr=series["times_gyr"],
            scale_factors=series.get("scale_factors"),
            symmetrize=True,
            orientations=series.get("orientations"),
        )
        print("history construction, s", perf_counter() - start)
        for step in h.intervals:
            if step is None:
                print("gap")
                continue
            a, b = step.before, step.after
            ids, i, j = np.intersect1d(a.ids, b.ids, return_indices=True, assume_unique=True)
            np.testing.assert_array_equal(np.sort(step.shared_ids), ids)
            np.testing.assert_allclose(step.mass_before.sum() + step.missing_mass, step.total_before)
            np.testing.assert_allclose(step.mass_after.sum() + step.birth_mass + step.entered_mass, step.total_after)
            change = step.exchange()
            norm = np.sum(np.abs(a.mass * a.fixed.lz)) + np.sum(np.abs(b.mass * b.fixed.lz))
            assert abs(float(change.residual)) <= 1.0e-12 * max(1.0, float(norm))
            for key in ("guiding_radius", "radius"):
                m = measure("matrix_" + key, lambda key=key, step=step: step.matrix(key))
                for weight, w in (("count", None), ("mass_before", a.mass[i]), ("mass_after", b.mass[j])):
                    pair = np.histogram2d(a.fixed[key][i], b.fixed[key][j], bins=(np.asarray(h.edges),) * 2, weights=w)[
                        0
                    ]
                    np.testing.assert_allclose(pair, m[weight], rtol=1e-12)
                    np.testing.assert_allclose(
                        m[weight].sum() + m.invalid[weight] + m.outside[weight], m.matched[weight]
                    )
            split = step.contributions()
            if split.effective_count:
                np.testing.assert_allclose(split.second_moment.sum(), split.total_rms**2, rtol=1e-10, atol=1e-12)
            stats = step.budget()
            print(
                "snapshots, matched, joint count, fixed RMS changes",
                a.snapshot,
                b.snapshot,
                len(ids),
                stats.joint.count,
                *[float(stats[k].rms) for k in ("radius", "guiding_radius", "lz", "jr", "jz")],
            )
        if opts.control:
            frozen_control(h, frames, opts)
    return model, np.asarray(f.position) @ rot.T, np.asarray(f.velocity) @ rot.T


def compare_circles(model, q, u, baseline):
    """Check the interpolated roots against the actual midplane force at each estimate."""
    import numpy as np

    from pynbodyext import properties as p
    from pynbodyext.kernels import circularity

    field = model.compile()
    limits = circularity.domain(model.components)
    covered = circularity.covered(q, limits, singular_origin=circularity.point_mass(model.components))
    mesh = circularity.radial_grid(np.linalg.norm(q[covered], axis=1), limits, np.array([0.0, 0.0, 1.0]))

    def circular(r):
        phi, a = field(np.outer(r, [1.0, 0.0, 0.0]))
        speed2 = -np.asarray(a)[:, 0] * r
        return speed2 * r**2, np.asarray(phi) + speed2 / 2

    for size in (128, len(mesh), 4096):
        c = (
            baseline
            if size == len(mesh)
            else p.guiding_centre(model, q, u, radii=np.geomspace(mesh[0], mesh[-1], size))
        )
        mask = c.valid
        equal = c.circularity_valid
        print(
            "Ring grid, Rg count, changed, equal energy count, changed",
            size,
            mask.sum(),
            (mask != baseline.valid).sum(),
            equal.sum(),
            (equal != baseline.circularity_valid).sum(),
        )
        if mask.any():
            r = np.asarray(c.guiding_radius)[mask]
            err = np.abs(circular(r)[0] / np.asarray(c.lz)[mask] ** 2 - 1.0)
            print("Relative angular momentum squared residual, median and maximum", np.median(err), err.max())
            both = r * (1 + 1e-5) <= limits[0]
            if both.any():
                t = r[both]
                h = t * 1e-5
                k2 = (circular(t + h)[0] - circular(t - h)[0]) / (2 * h * t**3)
                err = np.abs(k2 / np.asarray(c.kappa)[mask][both] ** 2 - 1.0)
                print(
                    "Epicyclic squared relative residual, count, median and maximum",
                    len(err),
                    np.median(err),
                    err.max(),
                )
        if equal.any():
            rc = np.asarray(c.circular_radius)[equal]
            err = np.abs(circular(rc)[1] - np.asarray(c.energy)[equal]) / (np.asarray(c.jc)[equal] / rc) ** 2
            print("Energy residual over circular speed squared, median and maximum", np.median(err), err.max())


def select(q, a, n):
    """Select disjoint difficulty strata in input order. These are not population fractions."""
    import numpy as np

    radius = np.hypot(q[:, 0], q[:, 1])
    keep = a.valid & a.frequency_valid.all(axis=1) & (radius > 1) & (radius < 14) & (np.abs(a.jphi) > 1)
    rows = []
    groups = []
    for name, mask in (
        ("low", a.low_momentum),
        ("eccentric", a.eccentricity > 0.7),
        ("commensurate", a.near_resonance),
        ("other", np.ones(len(keep), bool)),
    ):
        available = np.flatnonzero(keep & mask)
        chosen = available[np.linspace(0, len(available) - 1, min(n, len(available)), dtype=int)]
        rows.extend(chosen)
        groups.extend([name] * len(chosen))
        keep &= ~mask
    if not rows:
        raise ValueError("No complete coordinate triplets in the specified radial window.")
    return np.asarray(rows), np.asarray(groups)


def matched_isochrone(model):
    """Fit two toy scales to log circular speeds, independent of the orbit fits."""
    import numpy as np
    from scipy.optimize import least_squares

    from pynbodyext import properties as p

    r = np.geomspace(0.75, 15, 40)
    points = np.outer(r, [1, 0, 0])

    def vc(m):
        return np.sqrt(-r * np.asarray(m.acceleration(points))[:, 0])

    target = vc(model)
    if not np.isfinite(target).all() or np.any(target <= 0):
        raise ValueError("The toy fit requires a positive circular speed across the calibration grid.")
    result = least_squares(lambda s: np.log(vc(p.isochrone_potential(*np.exp(s))) / target), np.log([2e11, 2.0]))
    if not result.success:
        raise RuntimeError("Circular-speed fit did not converge.")
    print("Toy mass and scale, RMS log speed error", np.exp(result.x), np.sqrt(np.mean(result.fun**2)))
    return p.isochrone_potential(*np.exp(result.x))


def matched_confocal(model, spherical):
    """Calibrate one and two confocal components without using the orbit fits."""
    import numpy as np
    from scipy.optimize import least_squares

    from pynbodyext import properties as p

    radii = np.geomspace(0.75, 15, 40)
    plane = np.outer(radii, [1, 0, 0])

    def force(m):
        return np.concatenate(
            (-np.asarray(m.acceleration(plane))[:, 0], -np.asarray(m.acceleration(plane + [0, 0, 0.4]))[:, 2])
        )

    target = force(model)
    if not np.isfinite(target).all() or not np.all(target > 0):
        raise ValueError("Force calibration needs inward and restoring forces on the whole grid.")

    def component(mass, b, d):
        return p.isochrone_potential(mass, np.hypot(b, d), vertical_scale=b)

    def double(m1, b1, m2, b2, d):
        return component(m1, b1, d) + component(m2, b2, d)

    def fit(build, initial, low, high):
        start = np.clip(initial, low, high)
        result = least_squares(
            lambda s: np.log(force(build(*np.exp(s))) / target), np.log(start), bounds=(np.log(low), np.log(high))
        )
        if not result.success:
            raise RuntimeError("Confocal force fit did not converge.")
        params = np.exp(result.x)
        print("Masses and vertical scales, common focus", params, "active bounds", result.active_mask)
        print("RMS log errors in radial and vertical force", np.sqrt(np.mean(result.fun.reshape(2, -1) ** 2, axis=1)))
        return build(*params), params

    source = spherical.components[0]
    single, params = fit(component, [source["mass"], 0.4, source["scale_radius"]], [1e8, 0.02, 0.05], [1e13, 10, 20])
    mass, b, focus = params
    pair, _ = fit(double, [0.7 * mass, b, 0.5 * mass, 4, focus], [1e8, 0.02, 1e8, 0.1, 0.2], [1e13, 3, 1e13, 6, 20])
    return single, pair


def compare_toys(model, tr, confocal):
    """Keep the dynamical and angular-coverage diagnostics for each toy separately."""
    from pynbodyext import properties as p

    spherical = matched_isochrone(model)
    trials = [("oscillator", None, (4, 6)), ("speed fit", spherical, (4, 6))]
    if confocal:
        single, pair = matched_confocal(model, spherical)
        trials.extend([("oblate force fit", single, (6,)), ("confocal force fit", pair, (6,))])
    for label, toy, orders in trials:
        for order in orders:
            start = perf_counter()
            result = p.fit_orbit_actions(tr, toy=toy, max_order=order)
            print(label, "order, seconds, fit status", order, perf_counter() - start, counts(result))


def compare_tracks(model, q, u, groups, opts):
    """Check successful rows, quadrature, action stability and orbit fits separately."""
    import numpy as np

    from pynbodyext import properties as p

    start = perf_counter()
    tr = model.integrate(
        q, u, dt=opts.dt, steps=opts.steps, stride=opts.stride, method="dop853", rtol=opts.rtol, atol=opts.atol
    )
    print("Integration seconds, largest relative energy error", perf_counter() - start, np.max(tr.max_relative_error))
    idx = np.linspace(0, len(tr.time) - 1, 65, dtype=int)
    x, v = (np.asarray(c)[idx].reshape(-1, 3) for c in (tr.position, tr.velocity))
    a = p.orbital_actions(model, x, v)
    b = p.orbital_actions(model, x, v, order=128)
    joint = a.valid & b.valid
    scale = np.sum(abs(np.asarray(a.actions)[joint]), axis=1)
    if joint.any():
        diff = (np.asarray(a.actions)[joint] - np.asarray(b.actions)[joint]) / scale[:, None]
        print(
            "Joint support, p95 absolute action differences / L1 norm",
            joint.sum(),
            np.percentile(abs(diff), 95, axis=0),
        )
    values = np.asarray(a.actions).reshape(len(idx), len(q), 3)
    coverage = a.valid.reshape(len(idx), len(q)).mean(0)
    for name in np.unique(groups):
        keep = (groups == name) & (coverage > 0.75)
        if not keep.any():
            print(name, "supported / selected", 0, (groups == name).sum())
            continue
        scale = np.nanmedian(abs(values[:, keep]).sum(2), axis=0)
        scatter = np.nanstd(values[:, keep], axis=0) / scale[:, None]
        print(
            name,
            "supported / selected, median scatter / median L1 norm",
            keep.sum(),
            (groups == name).sum(),
            np.median(scatter, axis=0),
        )
    if opts.scan:
        start = perf_counter()
        s = p.scan_focal_lengths(model, tr, [0.2, 0.45, 0.8, 1.2, 1.65, 2.2, 2.8, 3.5, 4.5, 6.0, 8.0, 11.0])
        print("Scan seconds, status", perf_counter() - start, counts(s))
        rows = np.flatnonzero(s.valid)
        for j, coordinate in enumerate(("radial", "azimuthal", "vertical")):
            coverage = s.frequency_coverage[:, :, 1, j]
            common = (coverage[rows, 0] == 1) & (coverage[rows, s.choice[rows]] == 1)
            supported = rows[common]
            rates = s.frequency_scatter[:, :, 1, j]
            print("Held-out frequency scatter", coordinate, "common / validated", len(supported), len(rows))
            if len(supported):
                local = rates[supported, 0]
                chosen = rates[supported, s.choice[supported]]
                print(
                    "median default, selected, improvements",
                    np.median(local),
                    np.median(chosen),
                    (chosen < local).sum(),
                )
        for name in np.unique(groups):
            i = np.flatnonzero((groups == name) & s.valid & (s.coverage[:, 0, 1] == 1))
            if len(i):
                baseline = s.scatter[i, 0, 1]
                selected = s.scatter[i, s.choice[i], 1]
                print(
                    name,
                    "common validation count, median default and selected scatter, improvements",
                    len(i),
                    np.median(baseline),
                    np.median(selected),
                    np.count_nonzero(selected < baseline),
                )
            else:
                print(name, "no common validation support")
    compare_toys(model, tr, opts.confocal)


def counts(result):
    """Keep all failure modes in the printed denominator."""
    import numpy as np

    return {name: int(np.sum(result.reason == i)) for i, name in enumerate(result.reasons)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=Path.cwd())
    parser.add_argument("--particles", type=int, default=512, help="Size of the synthetic control.")
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--per-group", type=int, default=2, help="Maximum orbits per stratum.")
    parser.add_argument("--steps", type=int, default=2048)
    parser.add_argument("--dt", type=float, default=0.5, help="Integration time increment in Myr.")
    parser.add_argument("--stride", type=int, default=1, help="Record every Nth step.")
    parser.add_argument("--rtol", type=float, default=2e-10, help="Relative integration tolerance.")
    parser.add_argument("--atol", type=float, default=1e-12, help="Absolute integration tolerance.")
    parser.add_argument(
        "--confocal",
        action="store_true",
        help="Check an exact confocal control, then fit one and two flattened components to forces.",
    )
    parser.add_argument(
        "--control", type=int, default=0, help="Reintegrate up to N matched stars across the final interval."
    )
    parser.add_argument("--measurements", type=Path, help="Optional local portable series as described in the guide.")
    parser.add_argument("--scan", action="store_true", help="Also compare focal lengths on a flattened reference.")
    parser.add_argument(
        "--curves",
        action="store_true",
        help="Check circular roots and epicyclic frequencies against the force at three grid sizes.",
    )
    opts = parser.parse_args()
    if opts.control < 0 or (opts.control and not opts.measurements):
        parser.error("Use a nonnegative control size with --measurements.")
    if min(opts.particles, opts.repeats, opts.per_group, opts.stride) < 1 or not opts.dt > 0:
        parser.error("Use positive sizes, stride and time step.")
    if opts.steps < 64 * opts.stride or opts.steps % opts.stride:
        parser.error("Use a multiple of stride giving at least 64 saved time intervals.")
    load_source(opts.source, (), threads=1)
    from pynbodyext import properties as p

    measure = timer({}, opts.repeats)
    q, u = reference_points(opts.particles, measure)
    if opts.confocal:
        confocal_control(q, u, measure)
    if opts.measurements:
        model, q, u = read_series(opts.measurements, measure, opts)
    else:
        model = p.isochrone_potential(1e11, 3, vertical_scale=1)
    g = measure("guiding", lambda: p.guiding_centre(model, q, u))
    if opts.curves:
        compare_circles(model, q, u, g)
    a = measure("actions", lambda: p.orbital_actions(model, q, u))
    ad = measure("adiabatic", lambda: p.orbital_actions(model, q, u, method="adiabatic", gamma=1.0))
    print("Guiding, default, adiabatic status", counts(g), counts(a), counts(ad))
    rows, groups = select(q, a, opts.per_group)
    compare_tracks(model, q[rows], u[rows], groups, opts)


if __name__ == "__main__":
    main()
