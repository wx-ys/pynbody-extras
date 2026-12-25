"""Release checks surface defects instead of hiding incomplete tools."""

import pytest

from scripts.disclosure_docs import diagnostics, parse, validate


@pytest.mark.parametrize(
    ("body", "reason"),
    [
        ("Notes\n----\nText.", "Underline"),
        ("Parameters\n----------\n", "Empty"),
        ("Notes\n-----\nA\n\nNotes\n-----\nB", "Repeated"),
        ("Retunrs\n-------\nfloat", "Unknown"),
        ("Discovery\n---------\n{}", "Unknown"),
    ],
)
def test_heading_diagnostics(body, reason):
    _, errors = parse("An example.\n\n" + body)
    records = diagnostics("calculator/A", "a.py", 15, errors)
    assert records[0]["id"] == "calculator/A" and records[0]["file"] == "a.py"
    assert records[0]["line"] == 15 and records[0]["code"] == "D003"
    assert reason in records[0]["message"]


def test_missing_contract_and_mismatched_arguments_are_reported_together():
    row = {"summary": "Example", "sections": {"Parameters": "*args : float\nother : int"}}
    issues = dict(validate(row, strict=True, parameters=["args", "source"]))
    assert set(issues) == {"D002", "D101", "D102", "D103", "D104"}
    assert "source" in issues["D104"] and "other" in issues["D104"]
    assert "args" not in issues["D104"]
    assert validate({"summary": "", "sections": {}})[0][0] == "D001"


def test_descriptions_cannot_replace_notes_on_new_providers():
    row = {
        "summary": "Select a field.",
        "sections": {"Description": "A field.", "Returns": "int", "Examples": ">>> value = 1"},
    }
    assert not validate(row)
    assert validate(row, strict=True)[0][0] == "D101"


def test_other_parameters_share_the_l2_schema():
    from pynbodyext import disclose

    name = "pynbodyext.gravity.calculate_potential"
    other = disclose(name, section="Other Parameters", max_chars=16000)
    assert other["content"] in disclose(name, level=2, max_chars=16000)["content"]
