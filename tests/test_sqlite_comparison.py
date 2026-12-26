"""Validate the paired runner comparison independently of machine speed."""

import pytest


def _sample(seconds, changes):
    return {
        "seconds": {"setup": 0.5, "call": seconds, "teardown": 0.25},
        "file_sqlite": {"changed_commits": changes, "commit_ns": 4_000_000, "execute_ns": 1_000_000},
    }


def test_pair_uses_baseline_node_ids_and_counts_every_phase():
    from scripts.compare_sqlite_ci import paired_totals

    old = {"test_a": _sample(1, 2), "test_b": _sample(3, 5)}
    new = {"test_b": _sample(2, 4), "test_a": _sample(1, 1), "added": _sample(10, 20)}
    before, after = paired_totals(old, new)
    assert before["tests"] == after["tests"] == 2
    assert [before["seconds"], after["seconds"]] == [5.5, 4.5]
    assert [before["changed_commits"], after["changed_commits"]] == [7, 5]
    assert before["commit_s"] == pytest.approx(0.008)
    assert before["execute_s"] == pytest.approx(0.002)


def test_pair_rejects_empty_or_dropped_baseline():
    from scripts.compare_sqlite_ci import paired_totals

    with pytest.raises(ValueError, match="baseline"):
        paired_totals({}, {})
    with pytest.raises(ValueError, match="test_a"):
        paired_totals({"test_a": _sample(2, 3)}, {"test_b": _sample(2, 3)})


def test_pair_compares_outcomes_even_for_unchanged_ids():
    from scripts.compare_sqlite_ci import paired_totals

    passed = {"same": {**_sample(1, 3), "outcomes": {"setup": "passed", "call": "passed"}}}
    skipped = {"same": {**_sample(0, 0), "outcomes": {"setup": "skipped"}}}
    assert paired_totals(skipped, skipped)[0]["tests"] == 1
    with pytest.raises(ValueError, match="same"):
        paired_totals(passed, skipped)
