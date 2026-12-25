"""Exercise exact names, fuzzy-free substring filters and bounded reference sections."""

import pytest

from pynbodyext import disclose


@pytest.mark.parametrize(
    ("entry", "alias", "heading"),
    [
        ("DehnenBar", "Example", "Examples"),
        ("first_infall", "Definition", "Notes"),
        ("first_infall", "Output", "Returns"),
        ("iter_hdf5_particles", "Output", "Yields"),
        ("velocity_spectrum", "Inputs", "Parameters"),
        ("ppv_spectrum", "Composition", "See Also"),
    ],
)
def test_route_headings_follow_the_corresponding_api_text(entry, alias, heading):
    api = "pynbodyext.properties." + entry
    page = disclose(api, section=alias, start=2, max_chars=32)
    assert page["section"] == alias and page["source_section"] == heading
    assert page["lang"] == "en"
    assert page["content"] == disclose(api, section=heading, start=2, max_chars=32)["content"]
    with pytest.raises(KeyError):
        disclose(api, section="Missing heading")
