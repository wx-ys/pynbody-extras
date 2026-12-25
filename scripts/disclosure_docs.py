"""Parse NumPy-style source sections and validate published contracts before release."""

from __future__ import annotations

import re
from collections import Counter
from typing import Any

# One schema controls valid headings and the material sent at each depth.
LEVELS = {
    "L2": ["Parameters", "Other Parameters", "Returns", "Yields", "Attributes", "Raises"],
    "L3": ["Description", "Notes", "Warnings", "References"],
    "L4": ["See Also", "Examples"],
    "L5": ["Implementation"],
}
_HEADINGS = {heading for headings in LEVELS.values() for heading in headings}
_HEADER = re.compile(r"^([A-Za-z][A-Za-z ]*)\n(-+)[ \t]*$", re.MULTILINE)
_PARAM = re.compile(r"^(\*{0,2}\w+(?:,\s*\*{0,2}\w+)*)\s*:\s*\S", re.MULTILINE)


def parse(doc: str) -> tuple[dict[str, str], list[tuple[str, str]]]:
    """Split once. Do not silently merge repeated, misspelled or empty sections."""
    problems = []
    matches = list(_HEADER.finditer(doc))
    intro = doc[: matches[0].start()] if matches else doc
    description = intro.partition("\n")[2].strip()
    sections = {"Description": description} if description else {}
    for index, match in enumerate(matches):
        name = match[1]
        end = matches[index + 1].start() if index + 1 < len(matches) else len(doc)
        content = doc[match.end() : end].strip()
        if name not in _HEADINGS:
            problems.append(("D003", f"Unknown heading {name!r}"))
        if len(name) != len(match[2]):
            problems.append(("D003", f"Underline must match {name!r}"))
        if name in sections:
            problems.append(("D003", f"Repeated heading {name!r}"))
        if not content:
            problems.append(("D003", f"Empty section {name!r}"))
        sections[name] = content
    return sections, problems


def validate(row: dict[str, Any], *, strict: bool = False, parameters=None) -> list[tuple[str, str]]:
    """Check authored material before generated member examples can mask omissions."""
    issues = []
    summary = row["summary"]
    sections = row["sections"]
    if not summary:
        return [("D001", "Missing authored docstring")]
    if not summary.endswith(".") or "\n" in summary or re.search(r"\. [A-Z]", summary):
        issues.append(("D002", "Start with one distinguishing sentence ending in a period"))
    if row.get("visibility") == "member":
        return issues
    if not sections.get("Notes") and (strict or not sections.get("Description")):
        issues.append(("D101", "Document the definition in Notes"))
    if ">>>" not in sections.get("Examples", ""):
        issues.append(("D102", "Include a worked example with Python prompts"))
    if strict and not (sections.get("Returns") or sections.get("Yields")):
        issues.append(("D103", "Describe the output in Returns or Yields"))
    if parameters is not None:
        actual = Counter(
            name.strip().lstrip("*")
            for heading in ("Parameters", "Other Parameters")
            for group in _PARAM.findall(sections.get(heading, ""))
            for name in group.split(",")
        )
        expected = Counter(parameters)
        if expected != actual:
            issues.append(
                (
                    "D104",
                    f"Missing parameters {sorted((expected - actual).elements())}, "
                    f"unexpected or repeated {sorted((actual - expected).elements())}",
                )
            )
    return issues


def diagnostics(key, file, line, issues):
    return [{"id": key, "file": file, "line": line, "code": code, "message": reason} for code, reason in issues]
