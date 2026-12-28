# FEAT-0076 · English L0 to L5 discovery and compact API listings

> **Historical trial.** [ADR-069](../../adr/0069-flat-disclosure.md) replaced the action and domain routes described in this series with a flat catalogue. See the [current reader guide](../../agent/disclosure.md).

[简体中文](zh-CN.md) · [Previous evaluation](https://github.com/wx-ys/pynbody-extras/blob/aef4c7089f47f0a9febbe52ba8ded43fbaba27de/docs/work/TASK-0018/en.md) · [Reader decision](../../adr/0060-packaged-disclosure.md)

## Outcome

The historical trial evaluated compact listings and levels L0–L5. Its measurements apply to the reader builds named below.

[PR #132](https://github.com/wx-ys/pynbody-extras/pull/132) merged on 2026-12-24 (`36f0446`). [Verification](handoff.md)

## Requirement and compatibility

Give an external reader only the information needed at its current stage, through the existing read-only entry point. This explicit request supersedes the bilingual runtime and eager overview assumptions of FEAT-0074 and FEAT-0075. Keep bilingual contributor records and repository guides. Change the packaged schema and migrate overview tests to explicit levels. Retain paths, section aliases, pagination, scientific checks and the five actions. No execution, scientific imports, dispatch or changes to measurement results.

## Acceptance criteria

- [x] Provide L0 names, default L1 one-sentence summaries, L2 contracts, L3 definitions, L4 combinations and examples, L5 implementation and extension guidance. Report unavailable information honestly.
- [x] List all public classes and functions, filter by scope and role, preserve receiver aliases, support pagination and a compact map.
- [x] Cover every audited method and property with a source summary. Reject new gaps. Ship an English reader.
- [x] Test offline installed packages, rerun the English blind comparison and record token counts and correctness. Keep all changes local.

## Verification

Use focused tests, the public API inventory, generated catalogue, packaging and regression suites, and independent trials on paired prompts.

## Coverage in the local build

[Schema 2](../../agent/disclosure.md) exposes 675 public class and function definitions
(414 and 261), plus 1,414 methods and 325 properties on request. The audit previously
had 821 empty member summaries. Adding 715 source docstrings covered these, including
reused implementations. The reader also describes 239 default registrations. The
registry map uses registration paths as keys. The API map uses qualified Python names.
These counts are separate because a registration can refer to an existing API.

All 2,414 selectable definitions have a summary and L2 information, sometimes only a
signature or a declared type. In 1,712 member records L2 reports available annotations.
An inherited member has one definition and can have multiple receivers. The 366 without
a public alias are not guaranteed import paths. Inspect `Aliases` where available.
All 675 public tools expose examples, while 85 lack a separate science section.
Of the 1,739 members, 1,519 lack a distinct L3
and 1,658 lack a distinct L4. An unavailable level is explicit. Follow the owner when
appropriate. Of the registrations, 217 have no specific L3 or L4. Generic L5 guidance
is available for extension. All 305 scientific routes have L2–L5 material. A selected action can point
to an illustrative API without prescribing it for different scientific tasks.

## Blind comparison

Three rounds used separate installations of core and the same [English questions](cases.json).
Each round used three fresh agent contexts with four tasks each (Q1–4, Q5–8, Q9–12).
The agents had the public function and common argument names, no source, help, expected
answers or level hints beyond the reader itself. Each task began with `{}` and allowed
ten calls, including unsuccessful calls. The scoring criteria covered the scientific
decision, including when to stop for missing data. A correct decision does not imply
that every optional detail was mentioned. Only the two requested extension answers
per round were executed independently, on synthetic particles and measured cubes.

| Metric | Original `586864e` | First L0–L5 `62287b9` | Refined `eb35695` |
| --- | ---: | ---: | ---: |
| Correct primary decisions | 12/12 | 12/12 | 12/12 |
| Extension probes | 2/2 | 2/2 | 2/2 |
| Calls / invalid calls | 82 / 0 | 74 / 2 | 69 / 0 |
| Request tokens | 1,177 | 1,142 | 1,011 |
| Response tokens | 19,080 | 19,997 | 16,104 |
| Total tokens | 20,257 | 21,139 | 17,115 |
| Median tokens per task | 1,745 | 1,636.5 | 1,390 |

| Task | Original calls / tokens | First calls / tokens | Refined calls / tokens |
| --- | ---: | ---: | ---: |
| Q1 Fixed-window bar speed | 7 / 2388 | 7 / 2524 | 5 / 1777 |
| Q2 Catalogue identification | 7 / 1668 | 4 / 1103 | 5 / 1332 |
| Q3 Missing radial velocities | 3 / 820 | 7 / 1415 | 5 / 1044 |
| Q4 New particle calculator | 10 / 2444 | 8 / 2810 | 8 / 1858 |
| Q5 Sampled infall times | 6 / 1895 | 6 / 1997 | 5 / 1610 |
| Q6 Velocity power spectrum | 6 / 1453 | 5 / 1409 | 4 / 1059 |
| Q7 Convergence from particles | 7 / 1380 | 5 / 1120 | 5 / 993 |
| Q8 Outermost PPV fraction | 10 / 2337 | 10 / 2688 | 10 / 2177 |
| Q9 Streaming mass profile | 7 / 1822 | 5 / 1858 | 5 / 1701 |
| Q10 Missing peak rotation rate | 5 / 1073 | 5 / 1378 | 6 / 1448 |
| Q11 Stellar birth mass | 4 / 963 | 4 / 965 | 4 / 870 |
| Q12 Native speedup request | 10 / 2014 | 8 / 1872 | 7 / 1246 |

The first redesign cost 4.4% more tokens. Q1 tried a lowercase heading and Q3
mixed evidence with search. The refinement accepts unambiguous case-insensitive
headings, clarifies where to send evidence, shows a fixed bar window and avoids
repeated metadata and unrelated example signatures. On Q12 the first two rounds
requested profiling and correctness checks. The final answer explicitly set a
performance target before benchmarking. On the same 74 requests as the middle
round, the refined reader used 18,609 tokens. That replay keeps the redundant
second Q1 request and the invalid Q3 request. It is separate from the blind trial.

The independent final round cost 15.5% fewer tokens and 15.9% fewer calls than the
original. Q3 checked the fields twice and Q10 compared two input forms. Both cost
more. Q8 still exhausted its budget. The agent used `PPVSpectrum().process` on a
measured cube and returned a reusable reduction. The [probes](probes.py) verify
a single channel, zero total and a three-channel fraction of 0.7. The Q4 checks
cover strict distances, coincident distinct particles, zero velocity and unique
opposite-sign pairs, with expected mass products 6, 20 and 42 in solar masses squared.

This is a small repeated English task set in one model environment. The refinements
used earlier observations. Four tasks share each context. The costs cover compact
UTF-8 JSON requests and replies, encoded separately with `o200k_base`, excluding
prompt, reasoning, tool wrappers and the final answers. No general accuracy or
billing estimate follows from these counts.

## Controlled listing comparison

The [selection benchmark](selection.py) retrieved identical sets of 225 names over
68 families. Three summaries changed to move a second sentence into the description.
With known family paths, the old 293 requests used 51,779 tokens. The new 68 compact
requests used 6,341, down 87.8%. Including discovery of the seven subjects and family
paths gives 54,364 versus 8,966 tokens, down 83.5%. This deterministic task measures
complete selection maps independently of scientific decisions.

## Reproduce

Use each local commit's core wheel extracted to a separate root containing `pynbodyext`.
The [trace file](calls.json) stores request arguments, request and response token counts,
and SHA-256 of each compact response in order. [Replay](replay.py) checks every digest
including exceptions. The last installation also includes a standalone property return
description and an internal helper extraction. The same recorded responses were
checked against the resulting wheel.

```sh
python -I -S -X utf8 docs/work/FEAT-0076/replay.py before OLD_ROOT
python -I -S -X utf8 docs/work/FEAT-0076/replay.py after FIRST_ROOT
python -I -S -X utf8 docs/work/FEAT-0076/replay.py final FINAL_ROOT
python docs/work/FEAT-0076/selection.py OLD_ROOT FINAL_ROOT
uv run --no-sync python docs/work/FEAT-0076/probes.py
```

Pass `--payloads` to replay for independent retokenization. For token counting in
the selection benchmark, use an isolated optional `tiktoken==0.14.0` with a populated
`TIKTOKEN_CACHE_DIR`. No project dependency changed.
