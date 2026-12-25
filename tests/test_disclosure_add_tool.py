"""Add a calculator to a clean copy and exercise the public catalogue workflow."""

import json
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
    """

    threshold: float

    def calculate(self, sim, params=None):
        """Sum selected particle masses after unit conversion."""
        mass = sim["mass"].in_units("Msol")
        return float(mass[mass > params.threshold].sum())
'''

POST = '''"""Post provider with no facade export."""

from dataclasses import dataclass
from pynbodyext.calculate.nodes.post import Post


@dataclass(frozen=True)
class FixtureDouble(Post[int, int], name="fixture_double"):
    """Double an integer count.

    Returns
    -------
    int
        Twice the supplied count.

    Notes
    -----
    Operates on a detached scalar count without reading particles.

    Examples
    --------
    >>> from pynbodyext.extensions.posts.fixture import FixtureDouble
    >>> assert FixtureDouble().apply(3) == 6
    """

    def process(self, value: int) -> int:
        """Multiply the input count by two."""
        return 2 * value
'''

READER = """
import sys
sys.path.insert(0, sys.argv[1])
from pynbodyext import disclose

name = "pynbodyext.extensions.properties.fixture_wind.FixtureWindMass"
key = "calculator/FixtureWindMass"
matches = disclose(kind="calculator",query="FixtureWindMass")
assert matches == {key:"Sum outflow gas mass above a particle mass threshold."}, matches
assert disclose(name)["visibility"] == "export"
assert disclose(key,level=2)["entry"]==name
assert "threshold" in disclose(key,level=2)["content"]
assert "demo_populated" in disclose("binnd/query/population",level=2)["id"]
assert "binnd/query/population" not in disclose()
assert disclose("population")["id"]=="binnd/derived/demo_populated"
assert "binnd/derived/demo_populated" in disclose(query="population")
assert disclose("binnd/derived/demo_populated",level=2)["details"]["factory"]=="population"
assert disclose(kind="post", system="value")["post/value.fixture_double"] == "Double an integer count."
assert disclose("post/value.fixture_double",level=5)["implementation"].endswith("fixture.FixtureDouble")
science = disclose(key, level=3)["content"]
assert "m > threshold" in science and "preselected outflow particles" in science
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
    # The example in the contributor guide is the complete provider source.
    sample = (checkout / "pynbodyext/extensions/README.md").read_text(encoding="utf-8")
    column = sample.split("# pynbodyext/extensions/bin_derived/population.py", 1)[1].split("```")[0]
    (checkout / "pynbodyext/extensions/bin_derived/population.py").write_text(column, encoding="utf-8")
    (checkout / "pynbodyext/extensions/posts/fixture.py").write_text(POST, encoding="utf-8")
    module.write_text(CALCULATOR.replace("Examples", "Exampels"), encoding="utf-8")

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
    invalid = json.loads(run("scripts/build_disclosure.py", "--audit-docs", success=False))
    assert any(item["file"].endswith("fixture_wind.py") and item["code"] == "D102" for item in invalid["issues"])
    assert inventory.read_bytes() == original
    module.write_text(CALCULATOR, encoding="utf-8")
    run(refresh)
    run(refresh, "--check")

    # Read only the installed runtime files. Neither the source module nor its dependencies exist here.
    installed = tmp_path / "installed/pynbodyext"
    installed.mkdir(parents=True)
    for filename in ("__init__.py", "log.py", "_disclosure.py", "_disclosure.json.gz"):
        shutil.copyfile(checkout / "pynbodyext" / filename, installed / filename)
    example = run("-I", "-S", "-c", READER, str(installed.parent))
    run("-I", "-c", EXECUTE, str(checkout), stdin=example)
    run("-c", "from pynbodyext.calculate import Post; assert Post.qualified()['value.fixture_double']().apply(3) == 6")
