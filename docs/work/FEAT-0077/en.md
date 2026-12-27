# FEAT-0077 · Complete discovery details and discover documented tools automatically

> **Historical trial.** [ADR-069](../../adr/0069-flat-disclosure.md) replaced the action and domain routes described in this series with a flat catalogue. See the [current reader guide](../../agent/disclosure.md).

[简体中文](zh-CN.md) · [Baseline](https://github.com/wx-ys/pynbody-extras/blob/aef4c7089f47f0a9febbe52ba8ded43fbaba27de/docs/work/FEAT-0076/en.md)

## Outcome

The trial added automatic discovery and detail checks to the previous catalogue.

[PR #132](https://github.com/wx-ys/pynbody-extras/pull/132) merged on 2026-12-24 (`36f0446`). [Verification](handoff.md)

## Scope

Complete L3 and L4 for the public tool selection, its audited members and default registrations. Keep English runtime responses, stable L1 selection, source attribution and independently addressable sections. A member can share the correct receiver's material when it has no independent scientific definition. Explain operational constraints for infrastructure. Keep scientific calculations and public imports unchanged.

## Acceptance

- [x] Supply definitions, worked examples and explicit owner links where appropriate. Validate every selectable definition and registration.
- [x] Let contributors add a documented public tool without editing parallel indexes. Allow declared scientific routing, validate the protocol, and automate generation while keeping runtime discovery read-only.
- [x] Compare fresh English problems in independent installed environments with no source access, including token and correctness measures. Work and commit locally only.

## Verification

Use failing tests for the gaps, a new-tool integration fixture, isolated packaged readers, offline scientific probes, and full regression checks.

## Delivered coverage

The reference is the full L1 selection with `role="all", compact=True, limit=None` at `api` and `registry`. The 2,414 API definitions had 1,604 missing L3 and 1,658 missing L4 responses. Of 239 registrations, 217 lacked each level. Both counts now reach zero for both populations. Private sources, unlisted candidates, modules, value exports and type aliases remain outside this tool count. A cold installed reader traversed 4,593 nodes and 14,772 listed sections without importing the science stack.

| Material | L3 | L4 |
| --- | ---: | ---: |
| Exported classes and routines, own text | 675 | 675 |
| Member, own text | 283 | 144 |
| Member, shared receiver context or workflow | 1,251 | 300 |
| Member, registration | 2 | 17 |
| Member, interface or bound usage template | 203 | 1,278 |
| Registration, dedicated | 217 | 217 |
| Registration, linked | 22 | 22 |

Independent science includes particle diagnostics, PPV reductions, projected gas, clumps, images, volume and profile reductions, geometry, gravity and X-ray hardness. The 164 derived examples exercise actual measurements, including 71 hidden factory keys. Another 53 examples exercise registration syntax and operations, some as deferred plans. A binding template assumes named inputs. Its parse and signature checks cannot establish scientific validity or substitute for execution on the intended simulation.

## Authoring

Follow the [docstring protocol](../../agent/docstrings.md) and [refresh instructions](../../agent/disclosure.md). Public exports are discovered from source and signatures. An optional Discovery section declares routes, new families or links to actual default registrations. Without a module export list it also opts a public definition into the catalogue. An unexported helper with ordinary prose is insufficient. The installed reader never scans the checkout or the live registry. Existing curated scientific choices and built-in registration definitions are still maintained. New declared routes require no parallel topic or matrix edits.

## Blind trial

[Cases and criteria](cases.json) were fixed before the change. Each round used three fresh source-blind agents with four English problems each. They saw the question and only public responses from the corresponding local wheel via isolated Python. Each task began at the root with a ten-call cap. Agents could share experience within their own four problems. This single small trial tests plausible scientific tasks, without implying model-independent rates.

| Question | Before | After | Before calls / tokens | After calls / tokens | Replay tokens |
| --- | --- | --- | ---: | ---: | ---: |
| Q1 Orbital anisotropy | VelocityAnisotropy on r bins | grid["beta"] | 8 / 1284 | 4 / 555 | 555 |
| Q2 Cooling over free fall | FreeFallProfile, paired gas ratios | queries.free_fall(...).mean_cooling_to_free_fall | 5 / 1224 | 7 / 1390 | 1390 |
| Q3 Third neighbour | Projected periodic neighbour_density | Same, third radius zero gives NaN | 10 / 2215 | 8 / 1720 | 1758 |
| Q4 Signed change | Inferred fractional_change | Property, −0.75 and None | 8 / 1187 | 4 / 687 | 687 |
| Q5 Slit spectrum | PPVCube.position_velocity | Same, sum x and retain y | 8 / 1862 | 8 / 1565 | 1565 |
| Q6 Clump ancestry | ancestors and mask | Same, exclude self and ID zero | 5 / 819 | 6 / 838 | 838 |
| Q7 Weighted crossing | weighted_percentiles on a preselected bin | temp.icdf50@mass | 10 / 2436 | 10 / 1336 | 1570 |
| Q8 Photon hardness | hardness(photon=True) | Same, (H−S)/(H+S), y,x and NaN | 6 / 1127 | 6 / 924 | 924 |
| Q9 Circular speed | Correct distinction, RotationCurve | queries.rotation_curve().v_circ | 10 / 1198 | 7 / 862 | 862 |
| Q10 Projected area | BinAxis.annulus_area | Same, 3π and 12π, alias unchecked | 4 / 888 | 5 / 743 | 743 |
| Q11 Mass per dex | conditional_distribution | Same, edge-aligned cut, empty rows undefined | 5 / 1138 | 8 / 1778 | 1778 |
| Q12 Child mass fraction | Constructed a union reduction | Same, checked zero denominator | 9 / 1867 | 10 / 1654 | 1654 |

Both rounds gave 12/12 physically usable answers under the stated data assumptions. A stricter count requiring direct registered bin expressions for Q1, Q2, Q7 and Q9 rose from 8/12 to 12/12 overall. The baseline used four equivalent alternatives. Q1 and Q9 already identified the physical quantities. This stricter metric measures API selection. [Numerical probes](probes.py) check equivalence on a synthetic snapshot and run both generated Q12 reductions on nested groups with a background cell, a leaf, zero total and misaligned masses. The remaining answers were reviewed against the criteria and package tests. Some details were inferred, including the projected periodic mean. Correct answers alone do not imply explicit evidence at every step.

The 88 original requests cost 1,334 request and 15,911 response tokens. The new 83 cost 1,196 and 12,856, down 18.5% in total. Median total per question fell from 1,211 to 1,130. Q2, Q6 and Q11 grew. Six unavailable results fell to zero. One new Q7 request combined an API prefix with a public alias and raised KeyError. After accepting that spelling and clarifying the periodic normalization, hardness formula and weighted example, replaying those same 83 calls took 14,324 tokens with zero errors, 16.9% below baseline. This is a fixed replay, without a third set of agent decisions.

[Traces](calls.json) record each request, request count in tokens, response count in tokens and SHA-256 of compact UTF-8 response JSON. [Replay](replay.py) verifies these digests using `python -I -S -X utf8 docs/work/FEAT-0077/replay.py ROUND INSTALL_ROOT`. Use `before` for 5255c38, `after` for the intermediate blind reader and `final` for this commit. For independent recounting pass `--payloads` and count each compact JSON string using tiktoken 0.14.0, o200k_base, encode_ordinary. Prompts, tool envelopes, hidden reasoning and final answers are excluded. Intermediate wheels are local build products and excluded from Git. Run `uv run --no-sync python docs/work/FEAT-0077/probes.py` in the full workspace.
