"""Refresh or check the release inventory, built-in registry and installed reader in dependency order."""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Check tracked outputs without updating them.")
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    for script in (
        "refresh_routes.py",
        "refresh_query_types.py",
        "audit_api.py",
        "audit_registries.py",
        "build_disclosure.py",
    ):
        command = [sys.executable, "-I", "-X", "utf8", str(root / "scripts" / script)]
        if args.check:
            command.append("--check")
        code = subprocess.call(command, cwd=root)
        if code:
            raise SystemExit(code)


if __name__ == "__main__":
    main()
