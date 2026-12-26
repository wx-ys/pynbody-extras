"""Structural checks shared by the executable scientific examples."""

import inspect
import re


def science_sections(entry):
    """Validate common NumPy-style sections before running the entry's examples."""
    doc = inspect.cleandoc(entry.__doc__ or "")
    summary, *blocks = re.split(r"^([\w ]+)\n-+\n", doc, flags=re.MULTILINE)
    assert summary.splitlines()[0].endswith(".")
    sections = dict(zip(blocks[::2], blocks[1::2], strict=True))
    assert {"Notes", "See Also", "Examples"} <= sections.keys()
    return doc, sections
