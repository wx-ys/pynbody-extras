"""Add a calculator to a clean copy and exercise the public catalogue workflow."""

import shutil
import subprocess
import sys
from pathlib import Path

import pytest
from native_helpers import require_native

from scripts.disclosure_guides import SOURCES

ROOT = Path(__file__).resolve().parents[1]
CALCULATOR = '''"""A local measurement for an already selected outflow."""

from pynbodyext.calculate.nodes.properties import PropertyBase


@PropertyBase.dataclass
class FixtureWindMass(PropertyBase[float]):
    """Sum outflow gas mass above a particle mass threshold.

    Parameters
    ----------
    threshold : float
        Exclusive lower mass bound in solar masses.

    Returns
    -------
    float
        Selected mass in solar masses, zero for an empty selection.

    See Also
    --------
    RadialMassFlux : Measure a rate through a shell.

    Notes
    -----
    Sum m for m > threshold after converting each mass to solar masses.
    Supply preselected outflow particles. No crossing time is inferred.

    Examples
    --------
    >>> import pynbody
    >>> from pynbodyext.extensions.properties.fixture_wind import FixtureWindMass
    >>> sim = pynbody.new(gas=3)
    >>> sim["mass"] = pynbody.array.SimArray([1., 2., 5.], "Msol")
    >>> assert FixtureWindMass(threshold=2.0)(sim.gas) == 5.0

    Discovery
    ---------
    {"family":"measure/gas/flows","goal":"fixture_wind_mass","source":"particles",
     "requires":["mass"],"checks":{"units":"Mass must convert to Msol."},
     "scope":"Use only preselected outflow gas."}
    """

    signature_name = "pynbodyext.extensions.properties.fixture_wind.FixtureWindMass"
    threshold: float

    def calculate(self, sim, params=None):
        """Sum selected particle masses after unit conversion."""
        mass = sim["mass"].in_units("Msol")
        return float(mass[mass > params.threshold].sum())
'''

READER = """
import sys
sys.path.insert(0, sys.argv[1])
from pynbodyext import disclose

name = "pynbodyext.extensions.properties.fixture_wind.FixtureWindMass"
family = "measure/gas/flows"
for path in ("api", family):
    matches = disclose(path, role="measurement", query="FixtureWindMass", compact=True)
    assert matches == {name: "Sum outflow gas mass above a particle mass threshold."}, matches
assert disclose(name)["visibility"] == "export"
assert "threshold" in disclose(name, level=2)["content"]
route = disclose(family, goal="fixture_wind_mass", source="particles", fields=[])
assert route["details"]["entry"] == name
assert route["assessment"]["missing"] == ["mass"]
key = route["path"]
assert disclose(key, fields=["mass"])["assessment"]["unknown"] == ["units"]
assert disclose(key, fields=["mass"], checks={"units": True})["assessment"]["status"] == "ready"
science = disclose(key, level=3)["content"]
assert "m > threshold" in science and "Use only preselected outflow gas." in science
example = disclose(key, section="Example")["content"]
assert "FixtureWindMass(threshold=2.0)" in example
assert example in disclose(name + ".calculate", level=4)["content"]
assert not {"pynbody", "numpy", "pynbodyext.calculate", "pynbodyext.properties"} & set(sys.modules)
print(example)
"""

EXECUTE = """
import doctest, sys
sys.path.insert(0, sys.argv[1])
example = sys.stdin.read()
test = doctest.DocTestParser().get_doctest(example, {}, "FixtureWindMass", "<disclose>", 0)
assert test.examples
doctest.DebugRunner().run(test)
"""


@pytest.mark.slow
def test_new_calculator_discovered_without_changing_indexes(tmp_path):
    # Auditing gravity imports its compiled bindings even for a pure Python addition.
    require_native()
    from pynbodyext import _native

    checkout = tmp_path / "checkout"
    # Only the authored package, scripts, guides and bundled catalogue inputs.
    patterns = (
        *SOURCES,
        "scripts/*.py",
        "pynbodyext/**/*.py",
        "pynbodyext/**/*.css",
        "pynbodyext/**/*.mplstyle",
        "docs/agent/**/*.json",
        "docs/agent/inventory.csv",
    )
    for pattern in patterns:
        for source in ROOT.glob(pattern):
            target = checkout / source.relative_to(ROOT)
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source, target)
            if source.suffix == ".md" and (translation := source.with_suffix(".zh-CN.md")).exists():
                shutil.copyfile(translation, target.with_suffix(".zh-CN.md"))
    shutil.copy(_native.__file__, checkout / "pynbodyext")
    module = checkout / "pynbodyext/extensions/properties/fixture_wind.py"
    module.write_text(CALCULATOR, encoding="utf-8")

    def run(*args, stdin=None, success=True):
        proc = subprocess.run(
            [sys.executable, "-X", "utf8", *args],
            check=False,
            cwd=checkout,
            capture_output=True,
            encoding="utf-8",
            input=stdin,
        )
        assert (proc.returncode == 0) == success, proc.stdout + proc.stderr
        return proc.stdout + proc.stderr

    refresh = "scripts/refresh_disclosure.py"
    inventory = checkout / "docs/agent/inventory.csv"
    original = inventory.read_bytes()
    report = run(refresh, "--check", success=False)
    assert "stale" in report.lower(), report
    assert inventory.read_bytes() == original
    run(refresh)
    run(refresh, "--check")

    # Read only the installed runtime files. Neither the source module nor its dependencies exist here.
    installed = tmp_path / "installed/pynbodyext"
    installed.mkdir(parents=True)
    for filename in ("__init__.py", "log.py", "_disclosure.py", "_disclosure.json.gz"):
        shutil.copyfile(checkout / "pynbodyext" / filename, installed / filename)
    example = run("-I", "-S", "-c", READER, str(installed.parent))
    run("-I", "-c", EXECUTE, str(checkout), stdin=example)
