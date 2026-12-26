"""Scientific composition and bilingual examples independent of the retired route tree."""

import pytest

from pynbodyext import disclose


def test_ppv_product_and_composition_lead_to_the_same_spectrum():
    import numpy as np
    import pynbody
    from pynbody.array import SimArray

    from pynbodyext import properties
    from pynbodyext.calculate import Bin1D

    assert "velocity_edges" in disclose("calculator/PPVCube", section="Parameters")["content"]
    assert "result : mapping" in disclose("pynbodyext.properties.ppv_spectrum", section="Parameters")["content"]
    gas = pynbody.new(gas=2)
    gas["pos"] = SimArray([[0.5, 0.5, 0.0], [1.5, 0.5, 0.0]], "kpc")
    gas["vel"] = SimArray([[0.0, 0.0, -1.0], [0.0, 0.0, 1.0]], "km s^-1")
    gas["mass"] = SimArray([2.0, 3.0], "Msol")
    sky = Bin1D("x", edges=[0, 1, 2]) @ Bin1D("y", edges=[0, 1])
    cube = properties.PPVCube(sky, [-2, 0, 2])(gas)
    np.testing.assert_allclose(properties.ppv_spectrum(cube), [2.0, 3.0])


def test_cancelled_kinetic_integral_can_still_have_a_defined_centroid():
    import numpy as np
    import pynbody
    from pynbody.array import SimArray

    from pynbodyext.calculate import Bin1D
    from pynbodyext.properties import GasAperture, GasProjection

    route = disclose("pynbodyext.properties.gas_aperture", level=3)
    gas = pynbody.new(gas=2)
    gas["pos"] = SimArray([[0.5, 0.5, 0.5], [1.5, 0.5, 0.5]], "kpc")
    gas["vel"] = SimArray([[0.0, 0.0, -10.0], [0.0, 0.0, 10.0]], "km s^-1")
    for name, unit in [("rho", "Msol kpc^-3"), ("mass", "Msol"), ("ne", "cm^-3"), ("temp", "K")]:
        gas[name] = SimArray([1.0, 1.0], unit)
    sky = Bin1D("x", edges=[0, 1, 2]) @ Bin1D("y", edges=[0, 1])
    signal = GasAperture(2, center=(1, 0.5), source=GasProjection(sky))(gas)["kinetic_sz"]
    np.testing.assert_allclose(signal["integral"], 0.0, atol=1e-15)
    np.testing.assert_allclose(signal["centroid"], [1.0, 0.5])
    assert "absolute" in route["content"]


def test_flux_path_also_accepts_custom_band_names():
    from pynbodyext.properties import XRayBands, xray_band_table

    table = xray_band_table(
        [1e6, 1e8], [0.5, 1.5, 2.5], [[1.0, 2.0], [3.0, 4.0]], bands={"lo": (0.5, 1.5), "hi": (1.5, 2.5)}
    )
    with pytest.raises(ValueError, match="hardness"):
        XRayBands(table)
    assert XRayBands(table, hardness=None).hardness is None
    route = disclose("calculator/XRayBands", level=4)
    assert "XRayBands(table, hardness=None)" in route["content"]


def test_composed_bar_structure_does_not_require_velocities():
    from examples.stellar_bars import synthetic_disc
    from pynbodyext.calculate import Bin1D
    from pynbodyext.properties import BarStructure, FourierModes

    assert "vel" not in disclose("binnd/derived/A2", level=2)["details"]["particles"]
    rings = Bin1D("rxy", "0.5 kpc", "4.5 kpc", 4)
    plan = BarStructure(source=FourierModes(rings, modes=(2,), pattern_speed=False))
    sim = synthetic_disc()
    del sim["vel"]
    bar = plan(sim.star)
    assert bar["detected"] and float(bar["length"].in_units("kpc")) == pytest.approx(3.5)


def test_bilingual_source_guidance_runs_on_the_english_catalogue():
    import re

    from scripts.disclosure_guides import guide_records

    guide = "docs/agent/disclosure.md"
    variants = guide_records()[guide]
    examples = []
    for lang in ("en", "zh-CN"):
        blocks = []
        for title, text in variants[lang]["sections"].items():
            page = {"content": text}
            if lang == "en":
                page = disclose(guide, section=title, max_chars=16000)
                assert page["content"] == text and "next_start" not in page
            blocks.extend(re.findall(r"```python\n(.*?)```", page["content"], re.DOTALL))
        examples.append(blocks)
    assert examples[0] == examples[1] and len(examples[0]) == 3
    for block in examples[0]:
        exec(compile(block, guide, "exec"), {})
