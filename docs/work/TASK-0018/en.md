# TASK-0018 · Blind evaluation of the installed reader

> **Historical trial.** [ADR-069](../../adr/0069-flat-disclosure.md) replaced the action and domain routes described in this series with a flat catalogue. See the [current reader guide](../../agent/disclosure.md).

[简体中文](zh-CN.md) · [Reader guide](../../agent/disclosure.md) · [Handoff](handoff.md)

## Goal and acceptance

- [x] Test a user starting with only a question, available data and `disclose` across seven subjects. Keep packages and results local.
- [x] Check measurement choice, compatibility, missing information, postprocessing, a new particle calculator and the evidence threshold for native work.
- [x] Measure traffic and errors, improve discovery, repeat with fresh readers and run a separate set of questions.

## Protocol

Each round used three new agent contexts without the parent conversation. A and B each assigned four [questions](cases.json) per reader in order. C used [seven different questions](holdout.json) in groups of three, two and two. Readers got the prompts and original parameter names, never the criteria, expected operation, example paths or earlier answers. Each question started at the root, with up to ten calls. Questions in one context could share learning. The interface ran the corresponding installed core wheel under Python `-I -S` with no scientific imports. Readers were instructed to use only the recorded JSON interface. This was a behavioural test with a constrained wrapper, not an OS security boundary.

Score the reported plan against the per-question criterion. A correct stop counts. Check the actual estimator, upstream inputs and important scientific limitations. For Q4 and Q8 run the proposed extensions on synthetic data separately. This measures discovery and judgment. Most plans were reviewed against contracts without executing full analyses. These small same-model trials give no estimate of population accuracy.

## Outcome

[PR #132](https://github.com/wx-ys/pynbody-extras/pull/132) merged on 2026-12-24 (`36f0446`). [Verification](handoff.md)

A and B each met **12/12** decision criteria. Both stopped for absent velocities and absent time information, and deferred native work without profiling. B could additionally name the fixed-window result, reciprocal tie flags, crossing bounds and raw mass sum that were incomplete in A. The particle pair calculations and single-channel reductions worked in both rounds. With zero total weight A returned NaN and B explicitly refused the fraction.

| Case | Operation or extension | A calls / tokens | B calls / tokens |
| --- | --- | ---: | ---: |
| Q1 | DehnenBar | 10 / 1,963 | 10 / 2,925 |
| Q2 | crossmatch_catalogues | 10 / 1,832 | 7 / 1,677 |
| Q3 | RadialMassFlux | 10 / 2,550 | 6 / 1,542 |
| Q4 | PropertyBase | 10 / 2,678 | 10 / 2,302 |
| Q5 | first_infall | 10 / 2,331 | 10 / 2,375 |
| Q6 | velocity_spectrum | 10 / 2,189 | 7 / 1,594 |
| Q7 | LensingMap | 10 / 2,612 | 10 / 2,210 |
| Q8 | ppv_spectrum + PostprocessorBase | 10 / 2,407 | 10 / 2,004 |
| Q9 | chunked_profile | 10 / 2,423 | 8 / 2,278 |
| Q10 | PeakBar | 10 / 2,631 | 10 / 2,690 |
| Q11 | StarFormationRate | 10 / 2,349 | 7 / 1,635 |
| Q12 | ppv_spectrum | 10 / 1,987 | 10 / 2,198 |
| Total | | 120 / 27,952 | 105 / 25,430 |

Calls fell 12.5% and JSON tokens fell 9.0%. Median calls stayed at ten. Q1, Q5, Q10 and Q12 grew more expensive. The first reply naming the expected operation in its own title, entry or details.entry took a median of four calls in A and three in B. Total tokens through those replies fell from 15,875 to 12,000 (24.4%). That milestone does not imply that the user has verified inputs or finished the task.

A had five invalid requests. Four mixed evidence with a section and one put free text in selectors. These remain invalid by design. B had six errors, five from route headings used on API records and one from omitting the family with a complete identifier pair. C accepted all 105 B calls in a fixed replay. This checks compatibility, not how a fresh reader would change later calls.

| Holdout | Operation | Calls | Tokens |
| --- | --- | ---: | ---: |
| Q13 | spin_angle_deg | 8 | 1,567 |
| Q14 | GasSpecies | 8 | 2,141 |
| Q15 | neighbour_environment | 8 | 2,400 |
| Q16 | spin_flips | 10 | 1,858 |
| Q17 | ColumnDensity → CoveringFraction | 10 | 2,661 |
| Q18 | LeafGrid → leaf_ray | 10 | 1,934 |
| Q19 | lightcone_shells | 7 | 1,809 |
| Total | | 61 | 14,370 |

C met **7/7** criteria with no request errors. Q13, Q15 and Q17 needed an English reformulation after a Chinese search. The initial three results contained the intended route on four of seven questions. After updating the scientific labels, the original first queries retrieved the relevant option within three results on all seven in replay. Those queries are now regression cases. Q14 correctly stopped. The final catalogue also separates cooling time from interpreting the rate, exposing the specific energy and conditional electron input.

## Changes and limits

The root advertises scoped bilingual `routes=True` search. Short phrases return candidate inputs. Open a path to see the signature and checks. Search uses words and Han character pairs, so negations, synonyms and uncommon terms still need judgment. Only an exact, unique goal/source pair resolves without a path. For multiple matches the reader returns alternatives. API paths understand matching route headings and report the source heading. Scientific calculations are unchanged.

## Reproduction

[Recorded calls](calls.json) contain the request, request tokens, response tokens and SHA-256 of each compact JSON response, including exceptions. A, B and C correspond to `da362c1`, `5551abc` and `8411024`. Use the respective local installation directories below or equivalent package roots extracted at these commits. Exact replay verifies hashes before summing counts. `--recheck` counts errors against another version with token columns disabled.

```powershell
.venv/Scripts/python.exe -I -S -X utf8 docs/work/TASK-0018/replay.py a .cache/blind/a
.venv/Scripts/python.exe -I -S -X utf8 docs/work/TASK-0018/replay.py b .cache/blind/b
.venv/Scripts/python.exe -I -S -X utf8 docs/work/TASK-0018/replay.py c .cache/blind/c
.venv/Scripts/python.exe -I -S -X utf8 docs/work/TASK-0018/replay.py b . --recheck
uv run --no-sync python docs/work/TASK-0018/probes.py
```

Count each request and response separately with `tiktoken 0.14.0`, `o200k_base`, `encode_ordinary` on compact JSON with Unicode preserved. `--payloads` emits JSON lines of [request count, request text, reply count, reply text] for independent counting. The meter was isolated from the project environment. A used 1,877 request and 26,075 response tokens. B used 2,054 and 23,376. Exclude the task prompt, shell, model reasoning, context retransmission and final answer. These are interface tokens, not invoiced model usage.
