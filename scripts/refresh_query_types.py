"""Refresh the static query shortcuts from the same providers used at runtime."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TARGET = ROOT / "pynbodyext/calculate/bins/science.py"
START = "        # BEGIN shortcuts from scripts/refresh_query_types.py\n"
END = "        # END generated shortcuts\n"
PACKAGE = "pynbodyext.extensions.bin_derived"


def _shortcuts() -> str:
    """Reference the original functions so signatures, overloads and docstrings stay in sync."""
    from pynbodyext.calculate.bins.science import query_factories

    modules = set()
    bindings = []
    for name, factory in sorted(query_factories().items()):
        package, _, module = factory.__module__.rpartition(".")
        if package != PACKAGE:
            continue
        if getattr(sys.modules[factory.__module__], name, None) is not factory:
            raise ValueError(f"Expose query factory {module}.{name} at module level for type checking.")
        modules.add(module)
        bindings.append(f"        {name} = staticmethod(_{module}.{name})\n")
    imports = "".join(f"            {name} as _{name},\n" for name in sorted(modules))
    return f"        from {PACKAGE} import (\n{imports}        )\n\n" + "".join(bindings)


def refresh(path: Path, *, check: bool) -> bool:
    """Update only the generated region. In check mode leave a stale file untouched."""
    source = path.read_text(encoding="utf-8")
    before, start, rest = source.partition(START)
    _, end, after = rest.partition(END)
    if not start or not end:
        raise ValueError(f"Missing generated query shortcut markers in {path}.")
    expected = before + start + _shortcuts() + end + after
    if source != expected:
        if check:
            return False
        path.write_text(expected, encoding="utf-8")
    return True


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Check generated shortcuts without writing them.")
    args = parser.parse_args()
    sys.path.insert(0, str(ROOT))
    if not refresh(TARGET, check=args.check):
        raise SystemExit("Stale bin query shortcuts. Run scripts/refresh_query_types.py to update them.")


if __name__ == "__main__":
    main()
