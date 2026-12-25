"""Run the five independently readable action examples on the same synthetic stellar disc."""

import re
from pathlib import Path

import numpy as np
import pytest

from examples.stellar_bars import synthetic_disc
from pynbodyext import disclose

GUIDES = Path(__file__).resolve().parents[1] / "docs" / "agent"
ACTIONS = ("measure", "compose", "derive", "calculator", "native")


def sections(suffix):
    text = (GUIDES / f"actions{suffix}.md").read_text(encoding="utf-8")
    parts = re.split(r"^## (\w+) [^\n]+\n", text, flags=re.MULTILINE)
    assert tuple(parts[1::2]) == ACTIONS
    return dict(zip(parts[1::2], parts[2::2], strict=True))


@pytest.mark.parametrize("action", ACTIONS)
def test_action_example_is_language_independent_and_runs_in_isolation(action):
    def snippet(suffix):
        content = sections(suffix)[action].strip()
        if not suffix:
            guide = "docs/agent/actions.md"
            heading = next(h for h in disclose(guide)["sections"] if h.startswith(action + " "))
            assert content == disclose(guide, section=heading, max_chars=16000)["content"].strip()
        (block,) = re.findall(r"```python\n(.*?)```", content, flags=re.DOTALL)
        return block

    code = snippet("")
    assert code == snippet(".zh-CN")
    sim = synthetic_disc()
    scope = {"sim": sim, "__name__": __name__}
    if action != "compose":
        del sim["vel"]
    exec(compile(code, f"actions.md#{action}", "exec"), scope)
    if action == "measure":
        assert scope["bar"].detected
        assert float(scope["bar"].length.in_units("kpc")) == pytest.approx(3.5)
    elif action == "compose":
        values = scope["result"].value
        assert values["bar"]["detected"]
        np.testing.assert_allclose(values["modes"]["amplitude"][:, 0], [0.25, 0.40, 0.30, 0.05])
        assert float(values["bar"]["pattern_speed"].in_units("km s^-1 kpc^-1")) == pytest.approx(30)
    elif action == "derive":
        assert scope["fraction"] == pytest.approx(0.75)
        saved = scope["source"](sim.star)
        assert scope["job"].process(saved) == pytest.approx(0.75)
        stricter = scope["CoherentRingMassFraction"](source=scope["source"], min_bins=4)
        assert np.isnan(stricter.process(saved))
    elif action == "calculator":
        # Equal ring masses with radii 1, 2, 3 and 4 kpc, all at the same orientation.
        expected = np.average([0.25, 0.40, 0.30, 0.05], weights=[1, 2, 3, 4])
        assert scope["amplitude"] == pytest.approx(expected)
        sim.star["pos"].convert_units("pc")
        assert scope["RadiusWeightedA2"]()(sim.star) == pytest.approx(expected)
        sim.star["mass"][:] = 0
        assert np.isnan(scope["RadiusWeightedA2"]()(sim.star))
    elif action == "native":
        assert len(scope["times"]) >= 3 and all(t >= 0 for t in scope["times"])
        assert scope["reference"].detected
