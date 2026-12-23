"""Require an authored definition and example for each exported class and function."""


def test_exported_tools_have_own_context_and_worked_example():
    from scripts.disclosure_api import api_records

    gaps = {}
    for name, record in api_records().items():
        if record["visibility"] != "export" or record["role"] in {"module", "value", "type-alias"}:
            continue
        sections = record["sections"]
        definition = sections.get("Notes") or sections.get("Description", "")
        if not definition.strip() or definition.strip() == record["summary"]:
            gaps[name] = "L3"
        elif ">>>" not in sections.get("Examples", ""):
            gaps[name] = "L4"
    assert not gaps, gaps
