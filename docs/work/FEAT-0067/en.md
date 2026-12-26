# FEAT-0067 · Share colour choices and sources across astronomy plots

[简体中文](zh-CN.md) · [Issue #116](https://github.com/wx-ys/pynbody-extras/issues/116)

## Goal

Give a project one explicit set of field colours and annotation colours. Record who designed each curated map, how to obtain it and where it is useful. Follow the usage in ArepoVTK, Topsy and yt. Leave scientific data, recorded names, existing drawing defaults and Matplotlib settings intact.

## Acceptance criteria

- [x] Reproduce the 256 and 206 entries of the two ArepoVTK Cubehelix tables from Green's formula, including reversed maps. Compare SAURON independently with plotbin in both directions.
- [x] Resolve the original cmyt names on demand with the image extra. Keep the core import and other maps usable without cmyt.
- [x] Provide source information for curated maps including SAURON, cyclic angles and reversed names. Allow local, validated colour choices for fields and annotations.
- [x] Check images, panels and explorer replay. Provide a runnable comparison and bilingual configuration and attribution guide.
- [x] Share a JSON colour file between the AREPO and interactive examples. Preserve the recorded velocity map on replay. Resolve names on the first draw for tiles, scatter plots and streamlines.

## Verification

Run focused tests first. Compare every RGB entry to local references and inspect the rendered example. Run the repository checks and full test suite.

## Outcome

[PR #117](https://github.com/wx-ys/pynbody-extras/pull/117) merged on 2026-12-23 (`cc5fc78`). [Verification](handoff.md)

[Colour choices and references](../../plot_colors.md) link the source catalogue, [settings file](../../../examples/colors.json) and [comparison](../../../examples/viz_colors.py). The two Cubehelix maps matched every RGBA entry of both ArepoVTK tables in both directions. The two SAURON maps matched all 256 entries after plotbin registered first. The explorer produced identical PNG files before and after replay with the same settings on Windows.
