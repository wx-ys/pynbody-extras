"""Generate trusted replay and public import routes without executing providers."""

from __future__ import annotations

import argparse
import ast
import re
from importlib.util import resolve_name
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PACKAGE = ROOT / "pynbodyext"
TARGET = PACKAGE / "_routes.py"


def _adapter_names(tree: ast.Module, module: str) -> list[str]:
    """Read direct value Post declarations in a bin host without importing it.

    The declaring class may have a private name or other mixins. Only the
    imported Post protocol can authorize an adapter. Scientific Post families
    have separate loaders and must never enter this route table.
    """
    bases = {
        alias.asname or alias.name
        for statement in tree.body
        if isinstance(statement, ast.ImportFrom)
        and resolve_name("." * statement.level + (statement.module or ""), "pynbodyext.calculate.bins")
        == "pynbodyext.calculate.nodes.post"
        for alias in statement.names
        if alias.name == "Post"
    }
    routes = []
    for cls in tree.body:
        if not isinstance(cls, ast.ClassDef):
            continue
        parents = [b.value if isinstance(b, ast.Subscript) else b for b in cls.bases]
        if not any(isinstance(base, ast.Name) and base.id in bases for base in parents):
            continue
        keywords = {item.arg: item.value for item in cls.keywords}
        process = next((m for m in cls.body if isinstance(m, ast.FunctionDef) and m.name == "process"), None)
        if process is None or "_host" in keywords:
            continue
        if any(ast.unparse(d).rsplit(".", 1)[-1] == "abstractmethod" for d in process.decorator_list):
            continue
        for member in cls.body:
            if isinstance(member, (ast.Assign, ast.AnnAssign)):
                target = member.target if isinstance(member, ast.AnnAssign) else member.targets[0]
                if isinstance(target, ast.Name) and target.id == "family" and member.value is not None:
                    if not isinstance(member.value, ast.Constant) or member.value.value != "value":
                        raise ValueError(f"{module}.{cls.name} must use the value family for a structural adapter")
        name = keywords.get("name", ast.Constant(cls.name))
        if (
            None in keywords
            or not isinstance(name, ast.Constant)
            or not isinstance(name.value, str)
            or not name.value.isidentifier()
        ):
            raise ValueError(f"{module}.{cls.name} must declare a literal adapter identifier")
        routes.append(f"value.{name.value}")
    return routes


def _owners() -> tuple[dict[str, tuple[str, str]], dict[str, str], dict[str, str]]:
    signatures: dict[str, tuple[str, str]] = {}
    records: dict[str, str] = {}
    adapters: dict[str, str] = {}
    for path in sorted(PACKAGE.rglob("*.py")):
        if path == TARGET:
            continue
        module = ".".join(path.relative_to(ROOT).with_suffix("").parts).removesuffix(".__init__")
        tree = ast.parse(path.read_bytes(), filename=str(path))
        if path.parent == PACKAGE / "calculate" / "bins" and path.stem.isidentifier() and not path.stem.startswith("_"):
            for key in _adapter_names(tree, module):
                if key in adapters:
                    raise ValueError(f"Duplicate structural adapter {key!r} in {path.stem} and {adapters[key]}")
                adapters[key] = path.stem
        for node in tree.body:
            if not isinstance(node, ast.ClassDef):
                continue
            fields = {
                item.targets[0].id: item.value
                for item in node.body
                if isinstance(item, ast.Assign) and isinstance(item.targets[0], ast.Name)
            }
            if any(isinstance(base, ast.Name) and base.id == "Measurement" for base in node.bases):
                records[f"{module}.{node.name}"] = module
            if "signature_name" not in fields:
                continue
            name = ast.literal_eval(fields["signature_name"])
            if name in signatures:
                raise ValueError(f"Duplicate portable name {name!r} in {module} and {signatures[name][0]}")
            signatures[name] = (module, node.name)
    return signatures, records, adapters


def _facade(package: str) -> dict[str, str]:
    """Derive public lazy imports from the package's static type declarations."""
    path = PACKAGE.joinpath(*package.split("."), "__init__.py")
    names = {}
    parent = f"pynbodyext.{package}"
    for block in ast.parse(path.read_bytes()).body:
        if not isinstance(block, ast.If) or ast.unparse(block.test) != "TYPE_CHECKING":
            continue
        for node in block.body:
            if not isinstance(node, ast.ImportFrom):
                continue
            owner = resolve_name("." * node.level + (node.module or ""), parent)
            for alias in node.names:
                name = alias.asname or alias.name
                if name != alias.name:
                    raise ValueError(f"Lazy export {name} must match its owner's name in {path}")
                if name in names:
                    raise ValueError(f"Duplicate lazy export {name} in {path}")
                names[name] = owner if node.module else f"{owner}.{name}"
    return names


def measurement_index(text: str, routes: dict[str, str], filename: str) -> str:
    """Keep descriptions authored per module, deriving both name columns from the facade."""
    groups: dict[str, list[str]] = {}
    for name, module in routes.items():
        groups.setdefault(module, []).append(name)
    seen = set()
    separator = "、" if filename.endswith(".zh-CN.md") else ", "

    def names(match: re.Match[str]) -> str:
        path = (PACKAGE / "properties" / match[2]).resolve().relative_to(ROOT)
        owner = ".".join(path.parts)
        if owner in seen:
            raise ValueError(f"{filename}: duplicate owner {owner}")
        if owner not in groups:
            raise ValueError(f"{filename}: no public names for owner {owner}")
        seen.add(owner)
        return match[1] + separator.join(f"`{name}`" for name in groups[owner]) + " |"

    result = re.sub(r"^(\| `\w+` \| \[[^\]\n]+\]\(([.\w/]+)\.py\) \| [^|\n]+ \| )[^|\n]*\|$", names, text, flags=re.M)
    if missing := groups.keys() - seen:
        raise ValueError(f"{filename}: add a localized topic and implementation link for owner {sorted(missing)}")
    return result


def render(properties: dict[str, str] | None = None) -> str:
    signatures, records, adapters = _owners()
    blocks = ['"""Generated by scripts/refresh_routes.py. Keep this module free of imports."""']
    for name, data in (
        ("SIGNATURES", signatures),
        ("RECORDS", records),
        ("ADAPTERS", adapters),
        ("PROPERTIES", properties if properties is not None else _facade("properties")),
        ("CALCULATE", _facade("calculate")),
        ("BINS", _facade("calculate.bins")),
        ("NODES", _facade("calculate.nodes")),
        ("RUNTIME", _facade("calculate.runtime")),
        ("STORE", _facade("calculate.store")),
        ("VIZ", _facade("viz")),
    ):
        rows = [f"    {key!r}: {value!r}," for key, value in sorted(data.items())]
        blocks.append(f"{name} = {{\n" + "\n".join(rows) + "\n}")
    return "\n\n".join(blocks).replace("'", '"') + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    properties = _facade("properties")
    outputs = {TARGET: render(properties)}
    for filename in ("README.md", "README.zh-CN.md"):
        path = PACKAGE / "properties" / filename
        outputs[path] = measurement_index(path.read_text(encoding="utf-8"), properties, filename)
    for path, content in outputs.items():
        if not path.exists() or path.read_text(encoding="utf-8") != content:
            if args.check:
                raise SystemExit(f"Stale {path.name}. Run scripts/refresh_routes.py.")
            path.write_text(content, encoding="utf-8")


if __name__ == "__main__":
    main()
