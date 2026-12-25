"""Build the versioned, read-only catalogue shipped in core from the audited checkout."""

from __future__ import annotations

import argparse
import gzip
import json
import re
import sys
from importlib import import_module
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if __name__ == "__main__":
    sys.path.insert(0, str(ROOT))

from scripts import bar_discovery as bars
from scripts.disclosure_api import api_records
from scripts.disclosure_derived import derived_sections
from scripts.disclosure_guides import guide_records
from scripts.disclosure_matrices import add_matrices, make_route
from scripts.disclosure_members import add_member_examples
from scripts.disclosure_operations import operation_sections
from scripts.disclosure_protocol import collect_declarations, connect_routes
from scripts.disclosure_registry import registration_summary

TARGET = ROOT / "pynbodyext/_disclosure.json.gz"
ACTIONS = ("measure", "compose", "derive", "calculator", "native")
SUBJECTS = ("dynamics", "gas", "catalogues", "histories", "projection", "fields", "statistics")
ADVANCE = (
    (
        "No dedicated estimator matches the requested quantity and input contract.",
        "没有同时符合物理定义和输入契约的现成测量。",
    ),
    ("Existing operations cannot express the required transformation.", "组合现有操作仍无法表达所需变换。"),
    (
        "The result needs particle information unavailable to a derived field or postprocessor.",
        "需要直接访问派生字段或后处理器无法取得的粒子信息。",
    ),
    (
        "A verified implementation misses an explicit performance target and profiling locates the bottleneck.",
        "已有经验证的实现，但达不到明确的性能目标，且性能剖析已定位瓶颈。",
    ),
)


def _pair(kind: str, en: str, zh: str, **fields: object) -> dict:
    return {"kind": kind, "title": en, "zh-CN": {"title": zh}, **fields}


def _api(nodes: dict) -> dict[str, str]:
    """Keep definition paths distinct from public imports, including same-named modules."""
    # Retain every source file in the audit. Publish redirected modules once,
    # with the flat names attached to their canonical documentation below.
    records = {
        key: record
        for key, record in api_records().items()
        if record["role"] != "module" or getattr(sys.modules.get(key), "__name__", key) == key
    }
    aliases = {key: "api/" + key for key in records}
    aliases.update({alias: "api/" + key for key, row in records.items() for alias in row["aliases"]})
    nodes["api"] = _pair("index", "API by package", "按包查看 API", children=["api/pynbodyext"])
    for key, row in records.items():
        names = row.pop("aliases")
        sections = row["sections"]
        for field in ("parameters", "attributes"):
            values = row.pop(field)
            if values:
                sections[field.capitalize() + " list"] = "\n".join(values)
        if names:
            sections["Aliases"] = "\n".join(names)
        # A shared run() method has many unrelated subclasses. Never choose one arbitrarily.
        title = key
        if names and row["visibility"] != "member":
            title = min(names, key=lambda name: (name.count("."), len(name), name))
        nodes["api/" + key] = {"kind": "api", "title": title, **row}
    # A private implementation mixin can contribute public members without a class record.
    # Attach those members to the closest recorded ancestor and to their public receivers.
    for name, key in [(name, "api/" + name) for name in records] + list(aliases.items()):
        owner = name.rpartition(".")[0]
        while owner and owner not in records and owner not in aliases:
            owner = owner.rpartition(".")[0]
        if owner:
            parent = "api/" + owner if owner in records else aliases[owner]
            children = nodes[parent].setdefault("children", [])
            if key not in children and key != parent:
                children.append(key)
    for definition, record in records.items():
        if record["role"] == "module" or not nodes["api/" + definition].get("children"):
            continue
        path = "members/" + definition
        node = nodes["api/" + definition]
        nodes[path] = _pair(
            "members", "Methods and properties", "方法与属性", owner=node["title"], children=node["children"]
        )
        node["children"] = [path]
    return aliases


def _historical_paths(nodes: dict, aliases: dict) -> None:
    """Keep existing discovery bookmarks without copying records or importing at read time."""
    bins = "pynbodyext.calculate.bins"
    moved = {
        f"{bins}._measurements.{leaf}": f"{bins}.{leaf}"
        for leaf in ("_abundance", "_bars", "_deposition", "_dynamics", "_gas_maps", "_kinematics", "_radial", "_spin")
    }
    for name in ("geometry", "scatter", "upstream"):
        moved[f"{bins}._sph.{name}"] = f"{bins}._sph_{name}"
    moved[f"{bins}._sph._pynbody_render"] = f"{bins}._pynbody_render"
    for name in ("_canvas", "_navigation"):
        moved[f"pynbodyext.viz.interactive.{name}"] = f"pynbodyext.viz.{name}"
    for key, node in nodes.items():
        if node.get("role") == "module":
            name = key.removeprefix("api/")
            if previous := getattr(sys.modules.get(name), "__legacy_module__", None):
                moved[name] = previous

    for key in nodes:
        prefix, _, name = key.partition("/")
        if prefix not in ("api", "members"):
            continue
        owner = name
        while owner and owner not in moved:
            owner = owner.rpartition(".")[0]
        if owner:
            old = moved[owner] + name[len(owner):]
            alias = old if prefix == "api" else "members/" + old
            if aliases.setdefault(alias, key) != key:
                raise ValueError(f"Ambiguous historical route {alias}")

    # Derive old bookmarks from the live compatibility exports. A provider may
    # supply more than one class and a facade can draw from several providers.
    providers = "pynbodyext.extensions."
    roots = (providers, bins + "._measurements.")
    for key, node in nodes.items():
        name = key.removeprefix("api/")
        if node.get("role") != "module" or not name.startswith(bins + ".") or "._" in name:
            continue
        module = import_module(name)
        if "__getattr__" not in vars(module):
            continue
        for attr in dir(module):
            if attr.startswith("_"):
                continue
            obj = getattr(module, attr, None)
            owner = getattr(obj, "__module__", None)
            if attr == "register" and obj and owner == bins + "._groups":
                leaf = name.rpartition(".")[2]
                target = "api/" + providers + "bin_derived." + ("radial" if leaf == "science" else leaf) + ".register"
            elif isinstance(owner, str) and owner.startswith(roots):
                target = "api/" + owner + "." + obj.__qualname__
            else:
                continue
            if target in nodes:
                aliases.setdefault(f"{name}.{attr}", target)

    # A few historically importable helper functions are intentionally absent
    # from __all__. Preserve their links without advertising new public exports.
    for key, node in nodes.items():
        name = key.removeprefix("api/")
        if node.get("role") != "module" or not name.startswith("pynbodyext.properties."):
            continue
        for attr, obj in vars(import_module(name)).items():
            if attr.startswith("_") or not (getattr(obj, "__module__", "") or "").startswith(providers):
                continue
            target = "api/" + obj.__module__ + "." + obj.__qualname__
            if target in nodes:
                # Keep the verified wheel's alias order independent of the hash seed.
                for path in sorted({name, moved.get(name, name)}, reverse=True):
                    aliases.setdefault(f"{path}.{attr}", target)
    previous = {}
    for name, target in tuple(aliases.items()):
        if name.startswith("pynbodyext.") and not name.startswith(roots) and target[4:].startswith(roots):
            previous.setdefault(target[4:], []).append(name)
    previous[providers + "volume_posts.projections._VolumeImage"] = [bins + ".volumes._VolumeImage"]
    for key in nodes:
        prefix, _, name = key.partition("/")
        if prefix not in ("api", "members") or not name.startswith(roots):
            continue
        owner = name
        while owner:
            for path in previous.get(owner, ()):
                old = path + name[len(owner):]
                if prefix + "/" + old not in nodes:
                    aliases.setdefault(prefix + "/" + old, key)
                if prefix == "api":
                    aliases.setdefault(old, key)
            owner = owner.rpartition(".")[0]


def _guides(nodes: dict, guides: dict) -> None:
    nodes["guides"] = _pair("index", "Guides", "指南", children=[])
    nodes["examples"] = _pair("index", "Worked examples", "完整示例", children=[])
    for path, versions in guides.items():
        example = not path.endswith(".md")
        parent = "examples" if example else "guides"
        nodes[parent]["children"].append(path)
        nodes[path] = {"kind": "example" if example else "guide", **versions["en"]}
        if "zh-CN" in versions:
            nodes[path]["zh-CN"] = versions["zh-CN"]


def _registries(nodes: dict, aliases: dict, declared: dict[str, str]) -> str:
    data = json.loads((ROOT / "docs/agent/registries.json").read_text(encoding="utf-8"))
    nodes["registry"] = {
        "kind": "index",
        "title": "Default registrations",
        "children": [],
        "sections": {"Scope": "\n".join(data["scope"])},
        "details": data["counts"],
    }
    for group, entries in data.items():
        if not isinstance(entries, dict) or group == "counts":
            continue
        parent = "registry/" + group
        nodes["registry"]["children"].append(parent)
        nodes[parent] = {"kind": "index", "title": group, "children": []}
        for name, metadata in entries.items():
            key = parent + "/" + name
            nodes[parent]["children"].append(key)
            leaf = {"kind": "registration", "title": name, "details": metadata}
            implementation = metadata.get("implementation") if isinstance(metadata, dict) else None
            owner = declared.pop(key, None)
            if owner and implementation and aliases.get(implementation) != owner:
                raise ValueError(f"Conflicting implementation for {key}")
            if owner:
                leaf["summary"] = nodes[owner]["summary"]
            else:
                leaf["summary"] = registration_summary(group, name, metadata, nodes, aliases)
            target_key = owner or aliases.get(implementation)
            if target_key:
                leaf["children"] = [target_key]
            target = nodes.get(target_key)
            if target and {"Notes", "Examples"} <= target["sections"].keys():
                leaf["section_owner"] = target_key
                leaf["section_links"] = {"Definition": "Notes", "Example": "Examples"}
            elif group == "derived":
                leaf["sections"] = derived_sections(name, metadata)
            else:
                leaf["sections"] = operation_sections(group, name, metadata)
            if group == "statistics":
                words = [metadata["canonical"], *metadata["aliases"]]
                if "percentile" in metadata:
                    words.extend([metadata["method"], "weighted percentile", "weighted quantile"])
                leaf["keywords"] = words
            nodes[key] = leaf
    if declared:
        raise ValueError(f"Unknown default registrations: {sorted(declared)}")
    return data["package_version"]


def _actions(nodes: dict, guides: dict, aliases: dict) -> None:
    nodes[""] = _pair(
        "root",
        "Clarify ambiguous goals or missing inputs first. Stop at the first suitable action.",
        "先澄清目标和缺失输入。按顺序查找，满足科学要求即可停止。",
        children=list(ACTIONS),
        references=["api", "registry", "guides", "examples", "docs/agent/disclosure.md"],
    )
    nodes[""]["hint"] = (
        'Search query="quantity + input", routes=True, limit=3. L0 names, L1 summaries (default). '
        "Open one path with level=2 for inputs/outputs (fields/checks here only), 3 science, "
        '4 examples, 5 implementation, or section alone. Try disclose("api", compact=True), role filter, limit=None for all. '
        'Search bin queries and fields under "registry".'
    )
    links = {
        "measure": [
            "measure/bars",
            *("measure/" + topic for topic in SUBJECTS),
            "pynbodyext/properties/README.md",
            "docs/simulation_measurements.md",
        ],
        "compose": [
            "compose/prepare",
            "compose/pipeline",
            "compose/bins",
            "compose/observe",
            "compose/replay",
            "pynbodyext.calculate.Pipeline",
            "pynbodyext.calculate.Bin1D",
            "pynbodyext.calculate.BinND",
            "pynbodyext/calculate/README.md",
            "docs/agent/bars.md",
            "examples/stellar_bars.py",
        ],
        "derive": [
            "registry/derived",
            "registry/posts",
            "pynbodyext.calculate.derived",
            "pynbodyext.calculate.PostprocessorBase",
            "pynbodyext.calculate.Post",
            "pynbodyext/calculate/bins/README.md",
            "pynbodyext/calculate/REFERENCE.md",
        ],
        "calculator": [
            "pynbodyext.calculate.PropertyBase",
            "pynbodyext.calculate.Param",
            "pynbodyext/calculate/README.md",
            "pynbodyext/calculate/REFERENCE.md",
            "pynbodyext/calculate/runtime/README.md",
            "docs/agent/docstrings.md",
            "CONTEXT.md",
        ],
        "native": [
            "cpp/README.md",
            "pynbodyext/gravity/README.md",
            "pynbodyext.gravity.Gravity",
            "pynbodyext.calculate.bins.SphRender",
            "docs/design/architecture.md",
        ],
    }
    branches = {
        "prepare": (
            "Select and align particles",
            "选择粒子与对齐参考系",
            [
                "docs/arepo.md",
                "pynbodyext/filters/README.md",
                "pynbodyext/transforms/README.md",
                "docs/galaxy_diagnostics.md",
                "examples/_snapshot.py",
            ],
        ),
        "pipeline": (
            "Share dependencies across results",
            "在多个测量间共享依赖",
            [
                "pynbodyext.calculate.Pipeline",
                "pynbodyext/calculate/README.md",
                "pynbodyext.properties.FourierModes",
                "pynbodyext.properties.BarStructure",
                "examples/stellar_bars.py",
            ],
        ),
        "bins": (
            "Combine bin queries and profiles",
            "组合分箱查询与剖面",
            [
                "pynbodyext/calculate/bins/README.md",
                "registry/axes",
                "registry/query_factories",
                "registry/statistics",
                "registry/transforms",
                "registry/syntax",
                "registry/posts",
            ],
        ),
        "observe": (
            "Project, render and plot measurements",
            "投影、渲染与制图",
            [
                "pynbodyext/imaging/README.md",
                "pynbodyext/viz/README.md",
                "pynbodyext/plot/README.md",
                "registry/image_views",
                "docs/observation_panels.md",
                "docs/volume_rendering.md",
                "docs/conservative_starlight.md",
                "examples/imaging_panels.py",
            ],
        ),
        "replay": (
            "Store and reuse measured values",
            "保存与复用已有测量",
            [
                "pynbodyext/calculate/store/README.md",
                "docs/database.md",
                "pynbodyext.StudyTable",
                "pynbodyext.Database",
                "examples/save_results.py",
            ],
        ),
    }
    for name, (title, label, entries) in branches.items():
        nodes["compose/" + name] = _pair("topic", title, label, children=[aliases.get(x, x) for x in entries])
    for i, key in enumerate(ACTIONS):
        action = nodes[key] = {"kind": "action", "children": [aliases.get(x, x) for x in links[key]]}
        for lang, guide in guides["docs/agent/actions.md"].items():
            view = action if lang == "en" else action.setdefault(lang, {})
            heading, body = next((h, b) for h, b in guide["sections"].items() if h.startswith(key + " "))
            view.update(title=heading.split(" ", 1)[1], sections={"Example": body})
            if i < len(ADVANCE):
                action["next"] = ACTIONS[i + 1]
                view["advance_when"] = ADVANCE[i][lang == "zh-CN"]


def _table(body: str) -> dict:
    """Read the bilingual property tables, using source labels as stable topic ids."""
    rows = {}
    for line in body.splitlines():
        if line.startswith("| ["):
            _, source, title, names, _ = line.split("|")
            module = Path(source.split("](", 1)[1].split(")", 1)[0]).stem
            if module in rows:
                raise ValueError(f"Duplicate measurement topic {module!r}")
            rows[module] = (re.sub(r"\[([^\]]+)\]\(.*?\)", r"\1", title.strip()), re.findall(r"`(\w+)`", names))
    return rows


def _measurements(nodes: dict, guides: dict, aliases: dict) -> None:
    guide = guides["pynbodyext/properties/README.md"]
    en, zh = (list(guide[lang]["sections"].items())[1:] for lang in ("en", "zh-CN"))
    for subject, (title, body), (translation, chinese) in zip(SUBJECTS, en, zh, strict=True):
        key = "measure/" + subject
        references = re.findall(r"\(\.\./\.\./(docs/[\w/]+\.md)\)", body)
        if subject == "dynamics":
            references.append("docs/agent/bars.md")
        workflow = "docs/agent/workflows.md"
        references.append(workflow)
        nodes[key] = _pair("topic", title, translation, children=[], references=references)
        for lang in ("en", "zh-CN"):
            view = nodes[key] if lang == "en" else nodes[key][lang]
            view["sections"] = {"Workflow": guides[workflow][lang]["sections"][subject]}
        translated = _table(chinese)
        for module, (label, names) in _table(body).items():
            child = key + "/" + module
            local, other_names = translated.pop(module)
            if not names or names != other_names:
                raise ValueError(f"Inconsistent property names in {child}")
            nodes[key]["children"].append(child)
            nodes[child] = _pair("task", label, local, children=[aliases["pynbodyext.properties." + n] for n in names])
        if translated:
            raise ValueError(f"Unpaired property topics: {translated.keys()}")


def _contracts(nodes: dict, aliases: dict) -> None:
    """Attach reviewed input and validity checks to targets without copying their docstrings."""
    topics = json.loads((ROOT / "docs/agent/topics.json").read_text(encoding="utf-8"))
    paths = {
        child: child.rsplit("/", 1)[1] for subject in SUBJECTS for child in nodes["measure/" + subject]["children"]
    }
    paths.update({key: key for key in topics if key.startswith("compose/") or key in ACTIONS})
    for path, name in paths.items():
        node = nodes[path]
        record = topics.pop(name)
        local = record.pop("zh-CN")
        target = aliases[record["entry"]]
        if path.startswith("measure/") and target not in node["children"]:
            raise ValueError(f"Entry outside topic {path}: {target}")
        api = nodes[target]
        sections = api["sections"]
        links = {
            "Inputs": "Parameters",
            "Definition": "Notes",
            "Output": "Returns",
            "Composition": "See Also",
            "Worked example" if path in ACTIONS else "Example": "Examples",
        }
        for heading in links.values():
            if not sections.get(heading):
                raise ValueError(f"Missing {heading} for {path} at {target}")
        if ">>>" not in sections["Examples"] or api["visibility"] != "export":
            raise ValueError(f"Expected a public worked example at {target}")
        node["details"] = record
        node["zh-CN"]["details"] = {**record, **local}
        node["section_links"] = links
        node["keywords"] = [record["entry"], record["input_kind"], record["requires"], local["requires"]]
        if target not in node["children"]:
            node.setdefault("references", []).append(target)
    if topics:
        raise ValueError(f"Unlinked disclosure topics: {sorted(topics)}")


def _bar_route(nodes: dict, aliases: dict, goal: str, source: str, titles: list[str], route: dict) -> dict:
    """Reuse the pilot's source-specific requirements, checks and worked example."""
    fields = bars.required_fields(goal, source)
    frame = "centred face-on stellar disc in physical units" + (", rest-frame velocities" if goal != "shape" else "")
    local = "使用已定中心、正面朝向的恒星盘和物理单位" + ("，速度已转到静止系" if goal != "shape" else "")
    checks = {"frame": [frame, local]}
    evidence = {"frame": "confirmed"}
    if goal in ("shape", "peak"):
        evidence["geometry"] = "rxy"
        checks["geometry"] = [
            "Choose or verify ordered rxy annuli in the same frame.",
            "指定或核实同一参考系内有序的 rxy 环边界。",
        ]
    if source == "modes":
        evidence["mode2"] = "confirmed"
        checks["mode2"] = ["Require a single m=2 column.", "确认恰好有一列 m=2 模式。"]
    decision = bars.select(goal, source, fields, **evidence)
    if decision["status"] != "ready":
        raise ValueError(f"Invalid example for {goal}/{source}")
    limits = {
        "shape": "先核对 detected 再读长度和角度。相干旋臂也可能通过筛选。",
        "peak": "只测峰值环的瞬时转速。检查 detected 和转速是否有限，固定成员的估计不含径向流项。",
        "window": "平滑窗口含径向流项。检查 detected、reason 和转速，误差以已选窗口为条件。",
        "inertia": "检查平面四极矩是否退化。全样本惯量轴转速不能证明存在恒星棒。",
    }
    entries = [aliases[route["entry"]]]
    spec = {"entry": route["entry"], "requires": fields, "checks": checks, "scope": [decision["check"], limits[goal]]}
    cell = make_route(nodes, aliases, entries, goal, source, titles, spec)
    cell["section_links"].pop("Example")
    example = bars.describe(decision, "example")["doc"]
    if goal == "window":
        example += (
            "\n# Fixed window in kpc, bypassing automatic detection\nfixed = DehnenBar(region=(1.0, 4.0))(sim.star)"
        )
    cell["sections"] = {"Example": example}
    cell["references"].append("docs/agent/bars.md")
    if "science" in route:
        cell["children"].append(aliases[route["science"]])
    for part in (cell, cell["zh-CN"]):
        details = part["details"]
        details.update(required_frame=details["checks"]["frame"], check=details["scope"])
        if "geometry" in evidence:
            details["geometry"] = "rxy"
        if "mode2" in evidence:
            details["required_mode"] = 2
    return cell


def _bars(nodes: dict, aliases: dict) -> None:
    """Package the pilot's input matrix as conditional examples, never as a readiness claim."""
    catalog = bars.CATALOG
    nodes["measure/bars"] = _pair(
        "topic",
        "Stellar bars",
        "恒星棒",
        keywords=catalog["keywords"],
        matrix="measure/bars",
        children=[],
        references=["docs/agent/bars.md", "examples/stellar_bars.py", "registry/posts/profile.bar"],
        details={name: catalog[name] for name in ("composition", "products")},
    )
    labels = {
        "shape": "相干棒区间、长度、峰值强度和方向",
        "peak": "恒星棒峰值环的瞬时模式速度（最强合格环）",
        "window": "Dehnen 平滑窗口模式速度及条件误差",
        "inertia": "整个样本平面惯量主轴的转速",
    }
    inputs = {"stars": "恒星粒子", "grid": "已存或当前网格", "profile": "独立径向剖面", "modes": "傅里叶模式字典"}
    for goal, title in catalog["goals"].items():
        parent = "measure/bars/" + goal
        nodes["measure/bars"]["children"].append(parent)
        nodes[parent] = _pair("task", title, labels[goal], goal=goal, children=[])
        for source, routes in catalog["sources"].items():
            if goal not in routes:
                continue
            key = parent + "/" + source
            nodes[parent]["children"].append(key)
            route = catalog["routes"][routes[goal]]
            nodes[key] = _bar_route(nodes, aliases, goal, source, [title, labels[goal]], route)
            nodes[key]["keywords"].append(inputs[source])


def build() -> dict:
    """Assemble linked views and validate every link before serializing."""
    nodes: dict = {}
    guides = guide_records()
    aliases = _api(nodes)
    _guides(nodes, guides)
    add_member_examples(nodes)
    routes, registrations = collect_declarations(nodes)
    version = _registries(nodes, aliases, registrations)
    _actions(nodes, guides, aliases)
    _measurements(nodes, guides, aliases)
    _contracts(nodes, aliases)
    _bars(nodes, aliases)
    add_matrices(nodes, aliases, SUBJECTS, ROOT / "docs/agent/matrices")
    connect_routes(nodes, aliases, routes)
    _historical_paths(nodes, aliases)
    # Validate paired contributor sources above, but only ship English records.
    for key, node in nodes.items():
        node.pop("zh-CN", None)
        if "keywords" in node:
            node["keywords"] = [s for s in node["keywords"] if not re.search(r"[\u3400-\u9fff]", s)]
        if node.get("visibility") == "export" and node["role"] not in {"value", "module", "type-alias"}:
            sections = node["sections"]
            if not node["summary"].strip() or not (sections.get("Notes") or sections.get("Description")):
                raise ValueError(f"Missing summary or L3 definition: {key}")
            if ">>>" not in sections.get("Examples", ""):
                raise ValueError(f"Missing L4 example: {key}")
        if node.get("visibility") == "member" and not node["summary"].strip():
            raise ValueError(f"Missing member summary: {key}")
        for child in node.get("children", []) + node.get("references", []):
            if child not in nodes:
                raise ValueError(f"Broken disclosure link {key} -> {child}")
    return {"schema_version": 2, "package_version": version, "nodes": nodes, "aliases": aliases}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    data = build()
    if args.check:
        if not TARGET.is_file() or json.loads(gzip.decompress(TARGET.read_bytes())) != data:
            raise SystemExit("Stale catalogue. Run python scripts/build_disclosure.py")
    else:
        payload = json.dumps(data, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode()
        TARGET.write_bytes(gzip.compress(payload, compresslevel=9, mtime=0))
    print(f"{len(data['nodes'])} nodes, {TARGET.stat().st_size} compressed bytes")


if __name__ == "__main__":
    main()
