"""Checks for the opt-in comparison. Neither order nor timing determines success."""

import pytest


def test_require_same_complete_suite_and_verified_full_connections():
    from scripts.journal_ci import compare

    tests = {"one": {"seconds": {"call": 2.0}, "file_sqlite": {"changed_commits": 3}}}
    delete = {"tests": tests, "modes": {"delete/FULL": 5}, "process_s": 3.0, "pytest_s": 2.9}
    wal = dict(delete, modes={"wal/FULL": 5})
    paired = compare(delete, wal)
    assert paired["wal"]["changed_commits"] == paired["delete"]["changed_commits"] == 3
    assert paired["delete"]["opens"] == 5
    for invalid in ({}, {"delete/FULL": 2}, {"wal/NORMAL": 1}, {"wal/FULL": 0}):
        with pytest.raises(ValueError, match="journal"):
            compare(delete, dict(wal, modes=invalid))
    with pytest.raises(ValueError, match="cases"):
        compare(delete, dict(wal, tests={"two": tests["one"]}))
