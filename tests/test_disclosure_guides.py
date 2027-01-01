"""Check that packaged guide sections preserve science, language, code and example dependencies."""

from pathlib import Path

import pytest


@pytest.fixture(scope="module")
def guides():
    from scripts.disclosure_guides import guide_records

    return guide_records()


def test_guides_have_canonical_sorted_paths_and_real_translations(guides):
    assert list(guides) == sorted(guides)
    assert all(Path(key).is_file() and "\\" not in key and ".zh-CN." not in key for key in guides)
    required = {
        "README.md",
        "CONTEXT.md",
        "cpp/README.md",
        "examples/README.md",
        "docs/agent/bars.md",
        "pynbodyext/calculate/bins/MIGRATION.md",
        "pynbodyext/plot/image/REFERENCE.md",
    }
    required.update(p.as_posix() for p in Path("pynbodyext").rglob("README.md"))
    required.update(p.as_posix() for p in Path("docs").glob("*.md") if not p.name.endswith(".zh-CN.md"))
    assert all(list(guides[key]) == ["en", "zh-CN"] for key in required)
    for path in Path("pynbodyext").rglob("REFERENCE.md"):
        languages = ["en", "zh-CN"] if path.with_name("REFERENCE.zh-CN.md").is_file() else ["en"]
        assert list(guides[path.as_posix()]) == languages, path
    assert not any(key.startswith(("docs/work/", "docs/history/", "docs/adr/")) for key in guides)


def test_sections_preserve_scientific_setup_formulae_and_examples(guides):
    variants = guides["docs/fields_and_dynamics.md"]
    english = variants["en"]
    sections = english["sections"]
    assert next(iter(sections)) == english["title"]
    assert "sim = pynbody.new" in sections[english["title"]]
    modes = sections["Fourier modes and bar structure"]
    assert r"C_m=\sum_j" in modes and "p.FourierModes(" in modes and "```python" in modes
    assert "Align objects and time" not in modes
    assert "Fourier 模式与棒结构" in variants["zh-CN"]["sections"]
    assert (
        '<a id="peak"></a>'
        in guides["docs/agent/bars.md"]["en"]["sections"]["Measure coherent annuli and the peak speed"]
    )


def test_fenced_headings_and_subsections_do_not_break_text():
    from scripts.disclosure_guides import _markdown

    text = """# Title
Intro
## First
````python
## Code
```
## More code
````
### Nested
   ~~~
## Another example
   ~~~~
## First
    Indented code
"""
    sections = _markdown(text)["sections"]
    assert list(sections) == ["Title", "First", "First (2)"]
    assert sections["First"].splitlines() == text.splitlines()[3:-2]
    assert sections["First (2)"] == "    Indented code"


def test_example_text_is_complete_and_includes_sibling_helpers(guides):
    for path in [*Path("examples").glob("*.py"), Path("examples/colors.json")]:
        variants = guides[path.as_posix()]
        assert list(variants) == ["en"]
        assert variants["en"]["sections"] == {"Source": path.read_text(encoding="utf-8")}
    assert "peak-ring" in guides["examples/stellar_bars.py"]["en"]["title"]
