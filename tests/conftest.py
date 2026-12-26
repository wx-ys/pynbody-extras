from __future__ import annotations

import gc
import os
from pathlib import Path

import pynbody
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
TESTDATA = REPO_ROOT / "testdata"


@pytest.fixture(scope="session", autouse=True)
def _run_from_repo_root():
    """Make the ``testdata/...`` paths independent of where pytest was started."""
    previous = Path.cwd()
    os.chdir(REPO_ROOT)
    try:
        yield
    finally:
        os.chdir(previous)


@pytest.fixture(scope="session")
def _test_data():
    """
    Download pynbody's test packages only when a test actually asks for them.

    The old autouse version made every ``pytest`` run download about 1.1 GB,
    including pure unit tests.  Tests that need data are marked ``data`` (see
    ``pytest_collection_modifyitems`` below) and excluded from ``make test``.
    """
    import pynbody.test_utils

    try:
        pynbody.test_utils.ensure_test_data_available("gadget", "arepo")
    except Exception as exc:  # surface a download failure as a clear exit
        pytest.exit(f"Failed to prepare pynbody test data: {exc}", returncode=1)
    if not TESTDATA.exists():
        pytest.exit("Test data directory 'testdata' is missing after the download", returncode=1)
    return TESTDATA


def pytest_collection_modifyitems(config, items):
    """Mark any test that requests a data-backed fixture as ``data``."""
    data_fixtures = {"snap", "subfind"}
    for item in items:
        if data_fixtures.intersection(getattr(item, "fixturenames", ())):
            item.add_marker(pytest.mark.data)


@pytest.fixture(autouse=True)
def _data_marked_tests_have_data(request):
    """Fetch testdata only for tests marked ``data``, and only once per session."""
    if request.node.get_closest_marker("data"):
        request.getfixturevalue("_test_data")


@pytest.fixture
def extension_registry(monkeypatch):
    """Discover shipped bin providers before isolating test registrations."""
    from pynbodyext.calculate.bins import BIN_ALGORITHMS, BinNDResult
    from pynbodyext.calculate.bins.registries import AXIS_MEASURE_TYPES, AXIS_MEASURES, AXIS_PROPERTIES, DEFAULT_REGISTRY

    registry = DEFAULT_REGISTRY
    registry.derived_keys()
    monkeypatch.setitem(registry.derived._specs, BinNDResult, registry.derived._specs[BinNDResult].copy())
    monkeypatch.setattr(registry.stat, "_classes", registry.stat._classes.copy())
    monkeypatch.setattr(registry.pipeline, "_transforms", registry.pipeline._transforms.copy())
    monkeypatch.setattr(registry.pipeline, "versions", registry.pipeline.versions.copy())
    originals = [(table, table.copy()) for table in (BIN_ALGORITHMS, AXIS_MEASURE_TYPES, AXIS_MEASURES, AXIS_PROPERTIES)]
    yield registry
    for table, saved in originals:
        table.clear()
        table.update(saved)


@pytest.fixture(scope="session")
def graph():
    """Read-only package import graph for layout and dependency checks."""
    from import_graph import runtime_importers

    return runtime_importers(REPO_ROOT / "pynbodyext", package_root=REPO_ROOT)


@pytest.fixture(scope="session")
def disclosure_records():
    """Build the source inventory once for read-only documentation checks."""
    from scripts.disclosure_api import api_records

    return api_records()


@pytest.fixture(scope="session")
def _metadata_schema(tmp_path_factory):
    """Cache only empty schema bytes, never a live engine or a Database UUID."""
    pytest.importorskip("sqlalchemy")
    from pynbodyext.orm import AnalysisRepository

    path = tmp_path_factory.mktemp("orm") / "metadata.sqlite"
    repo = AnalysisRepository(f"sqlite:///{path}")
    repo.engine.dispose()
    return path.read_bytes()


@pytest.fixture(scope="session")
def _payload_schema(tmp_path_factory):
    pytest.importorskip("sqlalchemy")
    from pynbodyext.sql import SQLAlchemyResultStore

    path = tmp_path_factory.mktemp("store") / "payload.sqlite"
    store = SQLAlchemyResultStore(f"sqlite:///{path}")
    store.engine.dispose()
    return path.read_bytes()


@pytest.fixture
def metadata_url(tmp_path, _metadata_schema):
    """Give each ORM test its own writable file, including on parallel workers."""
    path = tmp_path / "metadata.sqlite"
    path.write_bytes(_metadata_schema)
    return f"sqlite:///{path}"


@pytest.fixture
def memory_metadata(_metadata_schema):
    """Private SQLite engine for single-threaded validation without a reopen."""
    import sqlalchemy as sa

    engine = sa.create_engine("sqlite://")
    try:
        with engine.begin() as conn:
            driver = conn.connection.driver_connection
            if hasattr(driver, "deserialize"):
                driver.deserialize(_metadata_schema)
            else:  # Some SQLite builds omit the serialization API.
                from pynbodyext.orm import Base

                Base.metadata.create_all(conn)
        yield engine
    finally:
        engine.dispose()


@pytest.fixture
def payload_url(tmp_path, _payload_schema):
    path = tmp_path / "payload.sqlite"
    path.write_bytes(_payload_schema)
    return f"sqlite:///{path}"


@pytest.fixture(scope="function")
def snap(_test_data):
    """
    Load a snapshot for tests that need the full gadget3 data set.
    """
    # total 4194304 particles, 2097152 dm + 2076907 gas + 20245 star
    f = pynbody.load(str(_test_data / "gadget3/data/snapshot_103/snap_103.hdf5"))
    yield f
    # explicit cleanup to release memory between modules
    del f
    gc.collect()


@pytest.fixture(scope="function")
def subfind(_test_data):
    """
    Load subhalo/subfind data for tests that need it.
    """
    f = pynbody.load(str(_test_data / "gadget3/data/subhalos_103/subhalo_103"))
    # total 382909 particles, 189613 dm + 172955 gas + 20341 star
    # halos count: 4226
    # halos[0] count: 15682 particles, 7869 dm + 4410 gas + 3403 star
    yield f
    del f
    gc.collect()
