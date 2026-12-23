"""Check infrastructure guide examples against isolated SQLite and in-process bindings."""

import doctest
import importlib
import inspect
import logging
import re

import pytest
from test_database_study import study_env  # noqa: F401
from test_log import logger  # noqa: F401
from test_orm_study import preflight_env  # noqa: F401

from pynbodyext.properties import ParamSum

ENTRIES = """
sql.SQLBackend sql.open_database sql.backend_for sql.insert_once sql.SQLiteFile sql.CheckpointResult
sql.SQLAlchemyResultStore
orm.LoadedInput orm.RunExecutionError orm.RunPersistenceError orm.RecordedRun orm.AssociationIssue
orm.AnalysisRepository orm.SelectionSpec orm.JobSpec orm.StudyCell orm.StudyReport orm.run_study
orm.StudyPersistenceError database.DatabasePersistenceError database.StudyExecutionError
database.StudyPersistenceError util.deps.NativeExtensionWarning util.deps.module_available
util.deps.native_import_error util.deps.native_unavailable_reason log.setlevel log.set_color log.set_format
""".split()


def _fail(*args, **kwargs):
    raise OSError("unavailable")


@pytest.mark.parametrize("path", ENTRIES)
def test_infrastructure_reference(path, request, tmp_path, monkeypatch):
    module, name = path.rsplit(".", 1)
    obj = inspect.unwrap(getattr(importlib.import_module(f"pynbodyext.{module}"), name))
    doc = inspect.cleandoc(obj.__doc__ or "")
    summary, *blocks = re.split(r"^([\w ]+)\n-+\n", doc, flags=re.MULTILINE)
    sections = dict(zip(blocks[::2], blocks[1::2], strict=True))
    assert summary.splitlines()[0].endswith(".")
    assert {"Examples", "See Also", "Notes"} <= sections.keys()
    if inspect.isfunction(obj):
        assert sections["Returns"].strip()
    if "Parameters" in sections:
        assert re.findall(r"^(\w+) : .+\n    \S", sections["Parameters"], re.MULTILINE) == list(
            inspect.signature(obj).parameters
        )
    elif hasattr(obj, "_fields") or hasattr(obj, "__dataclass_fields__"):
        assert re.findall(r"^(\w+) : .+\n    \S", sections["Attributes"], re.MULTILINE) == list(obj.__annotations__)
    elif inspect.isfunction(obj):
        assert not inspect.signature(obj).parameters
    else:
        assert sections["Attributes"].strip()
    env = {"folder": tmp_path}
    if module == "log":
        request.getfixturevalue("logger").addHandler(logging.StreamHandler())
    if module == "orm" and name in {
        "LoadedInput",
        "RecordedRun",
        "RunExecutionError",
        "RunPersistenceError",
        "StudyPersistenceError",
        "StudyCell",
        "StudyReport",
        "run_study",
    }:
        state = request.getfixturevalue("preflight_env")
        env.update(repo=state.repo, root_id=state.inputs[0].id)
        if name == "RunExecutionError":
            monkeypatch.setattr(state.repo, "_loaders", {"default": _fail})
        if name in {"RunPersistenceError", "StudyPersistenceError"}:
            monkeypatch.setattr(state.repo, "finish_run", _fail)
    if module == "database" and name != "DatabasePersistenceError":
        db, obj_ref, _ = request.getfixturevalue("study_env")
        env.update(study=db.study(objects=[obj_ref], calculations={"mass": ParamSum("mass")}), obj=obj_ref)
        if name == "StudyExecutionError":
            db.bind_loader("research", _fail)
        else:
            monkeypatch.setattr(db, "_finish_save", _fail)
    example = doctest.DocTestParser().get_doctest(doc, env, path, inspect.getfile(obj), 0)
    assert ">>> assert " in sections["Examples"]
    result = doctest.DocTestRunner().run(example)
    assert result.failed == 0 and result.attempted == len(example.examples)
