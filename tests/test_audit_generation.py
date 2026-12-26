"""Check the released documentation inventory against Python binding semantics."""


def test_inventory_omits_nonstandard_receiver_only():
    from scripts.audit_api import member_records

    class Example:
        def method(instance, a):
            pass

        @staticmethod
        def literal(self):
            pass

    names = {f"{__name__}.{Example.__qualname__}.{n}" for n in ("method", "literal")}
    rows = list(member_records(Example, {__name__}, names, set()))
    assert {row[0].split(".")[-1]: row[4] for row in rows} == {"method": "a", "literal": "self"}


def test_unknown_heading_cannot_hide_in_notes():
    from scripts.disclosure_docs import parse

    text = "Example.\nNotes\n-----\nGood.\nAdditional-Note\n---------------\nOther.\nExamples\n--------\n>>> 1"
    sections, problems = parse(text)
    assert any("Unknown heading" in msg for code, msg in problems if code == "D003")
    assert sections["Notes"] == "Good."
