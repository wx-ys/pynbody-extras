"""Bounded comparison of additive components with reusable fits and target evaluations."""

from collections.abc import Iterator
from dataclasses import dataclass
from heapq import heappop, heappush
from math import gcd, isqrt, prod
from typing import Any

import numpy as np

from pynbodyext.analysis._potential_sources import Partition
from pynbodyext.analysis.potential import PotentialModel, _combine_fields, _field_values
from pynbodyext.analysis.potential_quality import _assess
from pynbodyext.kernels import expansion
from pynbodyext.kernels._orbit_units import ResolvedField
from pynbodyext.kernels.orbit_units import GRAVITY, Field


@dataclass
class _Option:
    model: PotentialModel
    field: ResolvedField
    phi: np.ndarray
    force: np.ndarray
    statistics: dict[str, np.ndarray] | None
    cost: tuple[int, int, int]


def _covers(c: dict[str, Any], q: np.ndarray) -> bool:
    return c["kind"] != "cylindrical" or (
        np.hypot(q[:, 0], q[:, 1]).max() <= c["radii"][-1]
        and q[:, 2].min() >= c["heights"][0]
        and q[:, 2].max() <= c["heights"][-1]
    )


@dataclass
class SearchPlan:
    """Feasible menu and deterministic counters before any force calculation."""

    combinations: list[tuple[int, ...]]
    usage: dict[str, int]


def _affordable(menus: list[list[int]], terms: list[dict[int, int]], cap: int) -> Iterator[tuple[int, ...]]:
    """Visit only affordable combinations, smallest term counts first."""
    ranked = [sorted(menu, key=t.__getitem__) for menu, t in zip(menus, terms, strict=True)]
    minimum = sum(t[menu[0]] for menu, t in zip(ranked, terms, strict=True))
    pending = [(minimum, (0,) * len(menus), 0)]
    while pending:
        cost, ranks, start = heappop(pending)
        chosen = tuple(menu[k] for menu, k in zip(ranked, ranks, strict=True))
        yield chosen
        # Increment component ranks in nondecreasing component order. This
        # gives every tuple one path from the minimum, even when costs tie.
        for j in range(start, len(ranked)):
            k = ranks[j] + 1
            if k == len(ranked[j]):
                continue
            price = cost - terms[j][chosen[j]] + terms[j][ranked[j][k]]
            if price <= cap:
                heappush(pending, (price, (*ranks[:j], k, *ranks[j + 1 :]), j))


def plan_search(
    parts: list[Partition], points: np.ndarray, order: int, max_candidates: int, max_terms: int | None
) -> SearchPlan:
    """Check domain and term limits before sampling a potentially costly reference."""
    usage = {"projections": 0, "gravity_samples": 0}
    menus = []
    for part in parts:
        valid = [i for i, c in enumerate(part.settings) if _covers(c, points)]
        if not valid:
            raise ValueError("Targets outside every candidate domain for a component.")
        menus.append(valid)
    usage.update(possible=prod(len(p.settings) for p in parts), in_domain=prod(map(len, menus)))
    terms = [
        {j: expansion.cost(p.settings[j], len(p.xyz), order)[0] for j in menu}
        for p, menu in zip(parts, menus, strict=True)
    ]
    minimum = sum(min(t.values()) for t in terms)
    if max_terms is not None:
        if minimum > max_terms:
            raise ValueError("No in-domain combination fits max_terms.")
        # Exclude options that exceed the budget even with the smallest partners.
        for menu, t in zip(menus, terms, strict=True):
            room = max_terms - minimum + min(t.values())
            menu[:] = [j for j in menu if t[j] <= room]
    total = prod(map(len, menus))
    limit = min(total, max_candidates)
    usage["scheduled"] = limit
    # A regular linear stride across two equal menus can visit just their
    # diagonal. Use a coprime golden-ratio stride for bounded product searches.
    step = 1
    if len(parts) > 1 and limit < total:
        step = (isqrt(5 * total * total) - total) // 2
        while gcd(step, total) != 1:
            step += 1
    plans = []
    for i in range(limit):
        code = (i * step) % total if len(parts) > 1 else i * (total - 1) // max(1, limit - 1)
        combination = []
        for menu in reversed(menus):
            code, j = divmod(code, len(menu))
            combination.append(menu[j])
        index = tuple(reversed(combination))
        if max_terms is None or sum(t[j] for t, j in zip(terms, index, strict=True)) <= max_terms:
            plans.append(index)
    if max_terms is not None and len(plans) < limit < total:
        # Keep the diverse scheduled choices. Fill rejected slots without
        # scanning an unbounded product of expensive combinations.
        scheduled = set(plans)
        for index in _affordable(menus, terms, max_terms):
            if index not in scheduled:
                plans.append(index)
                if len(plans) == limit:
                    break
        usage["budget_replacements"] = len(plans) - len(scheduled)
    usage["evaluated"] = len(plans)
    return SearchPlan(plans, usage)


def _fit(
    part: Partition,
    indices: set[int],
    points: np.ndarray,
    usage: dict[str, int],
    order: int,
    threads: int,
    bootstrap: int,
    seed: int,
    protect: tuple[int | tuple[int, int, int], ...],
) -> Iterator[tuple[int, _Option]]:
    specs = {i: part.settings[i] for i in sorted(indices)}
    if any(c["kind"] == "cylindrical" for c in specs.values()):
        part.solver_for(order)
    for i, c, stats in expansion.fit_components(
        part.xyz,
        part.mass,
        specs,
        part.solver,
        part.eps,
        part.kernel,
        threads,
        bootstrap,
        seed,
        protect,
        usage,
        part.resampled_solvers(order, bootstrap, seed),
    ):
        model = PotentialModel(gravity=GRAVITY, components=(c,))
        field = model._field()
        phi, force = _field_values(field, points)
        yield i, _Option(model, field, phi, force, stats, expansion.cost(specs[i], len(part.xyz), order, bootstrap))


def _choices(
    parts: list[Partition],
    combos: list[tuple[int, ...]],
    points: np.ndarray,
    usage: dict[str, int],
    order: int,
    threads: int,
    bootstrap: int,
    seed: int,
    protect: tuple[int | tuple[int, int, int], ...],
) -> Iterator[tuple[int, list[_Option]]]:
    """Stream single fields. Cache reusable components only for combinations."""
    options = [
        _fit(p, {c[j] for c in combos}, points, usage, order, threads, bootstrap, seed + j, protect)
        for j, p in enumerate(parts)
    ]
    if len(parts) == 1:
        order_map = {c[0]: i for i, c in enumerate(combos)}
        for k, option in options[0]:
            yield order_map[k], [option]
        return
    fitted = [dict(group) for group in options]
    for i, combo in enumerate(combos):
        yield i, [group[j] for group, j in zip(fitted, combo, strict=True)]


def _assemble(choice: list[_Option]) -> tuple[PotentialModel, Field, tuple[np.ndarray, np.ndarray]]:
    first = choice[0]
    if len(choice) == 1:
        return first.model, first.field, (first.phi, first.force)
    model = first.model
    phi, force = first.phi.copy(), first.force.copy()
    for part in choice[1:]:
        model = model + part.model
        phi += part.phi
        force += part.force
    return model, _combine_fields([part.field for part in choice]), (phi, force)


def _record(i: int, combo: tuple[int, ...], report: dict[str, Any], choice: list[_Option]) -> dict[str, Any]:
    terms, fit, evaluation = map(sum, zip(*(p.cost for p in choice), strict=True))
    regions = {}
    for name, group in report["regions"].items():
        keys = {
            "absolute",
            "force",
            "tangential",
            "radial",
            "vertical",
            "direction",
            "m1",
            "m2",
            "m1_phase",
            "m2_phase",
        }
        keys.update(report["limits"][name])
        regions[name] = {k: group[k]["p95"] for k in sorted(keys) if k in group}
    return {
        "index": i,
        "choices": combo,
        "terms": terms,
        "fit_work": fit,
        "evaluation_work": evaluation,
        "regions": regions,
        "score": report["score"],
        "missing": report["missing"],
        "max_resolved_ratio": report["max_resolved_ratio"],
        "passed": report["passed"],
        "failed": report["failed"],
        "mass_error": report["mass_error"],
    }


def _pareto(entries: list[dict[str, Any]]) -> tuple[int, ...]:
    # Missing constraints never rank ahead of a complete comparison. For
    # incomplete candidates compare the number missing, then the known error.
    performance = sorted({(e["missing"], e["max_resolved_ratio"]) for e in entries})
    ranks = {value: i for i, value in enumerate(performance)}
    costs = np.array(
        [[e["fit_work"], e["evaluation_work"], ranks[e["missing"], e["max_resolved_ratio"]]] for e in entries]
    )
    return tuple(i for i, row in enumerate(costs) if not ((costs <= row).all(axis=1) & (costs < row).any(axis=1)).any())


def _priority(e: dict[str, Any], evaluations: int) -> tuple[Any, ...]:
    work = e["fit_work"] + evaluations * e["evaluation_work"]
    accuracy = (e["missing"], e["max_resolved_ratio"])
    rest = (e["evaluation_work"], e["terms"], e["index"])
    if e["passed"]:
        return 0, work, accuracy, rest
    return 1, accuracy, work, rest


def search(
    partitions: dict[str, Partition],
    points: np.ndarray,
    regions: dict[str, slice],
    ref: tuple[np.ndarray, ...],
    budget: dict[str, dict[str, float]],
    floor: float,
    step: float | None,
    *,
    plan: SearchPlan,
    evaluations: int,
    order: int,
    threads: int,
    protect: tuple[int | tuple[int, int, int], ...],
    bootstrap: int,
    seed: int,
) -> tuple[PotentialModel, Field, dict[str, Any]]:
    """Compare sums on the same targets. Only the winner sees the validation sample."""
    parts = list(partitions.values())
    combos, usage = plan.combinations, plan.usage.copy()
    probes = any({"density", "tidal"} & limits.keys() for limits in budget.values())
    entries: list[dict[str, Any]] = [{} for _ in combos]
    winner = -1
    best: list[_Option] = []
    for i, choice in _choices(parts, combos, points, usage, order, threads, bootstrap, seed, protect):
        model, field, values = _assemble(choice)
        report = _assess(model, field, points, regions, ref, budget, floor, step, derivatives=probes, values=values)
        entries[i] = _record(i, combos[i], report, choice)
        if winner < 0 or _priority(entries[i], evaluations) < _priority(entries[winner], evaluations):
            winner, best = i, choice
    picked = combos[winner]
    choice = best
    model, field, values = _assemble(choice)
    selection = _assess(model, field, points, regions, ref, budget, floor, step, values=values)
    source = {}
    for j, (name, part) in enumerate(partitions.items()):
        index = picked[j]
        source[name] = dict(
            **part.metadata,
            settings=part.settings[index],
            candidates=tuple(part.settings),
            statistics=choice[j].statistics,
            seed=seed + j,
            noise_method=(
                "poisson_grid"
                if part.settings[index]["kind"] == "cylindrical" and bootstrap
                else "none"
                if choice[j].statistics is None
                else "poisson"
                if bootstrap
                else "influence"
            ),
            noise_available=choice[j].statistics is not None and part.metadata["positive_count"] > 1,
        )
    result = {
        "source": source,
        "source_mass": selection["source_mass"],
        "asymptotic_mass": selection["asymptotic_mass"],
        "search": usage,
        "pareto": _pareto(entries),
        "selected": winner,
        "candidates": tuple(entries),
        "selection": selection,
    }
    return model, field, result
