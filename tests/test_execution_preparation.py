"""A fresh root shares preparation, while its children still share cached results."""

from calculate_helpers import MassSum, make_pipeline, make_sim

from pynbodyext.calculate.result import reports
from pynbodyext.calculate.result.repr import ResultRepr
from pynbodyext.calculate.runtime.cache import RuntimeCache
from pynbodyext.calculate.runtime.progress import NullProgressSink


def test_progress_counts_a_shared_dag_during_validation(monkeypatch):
    node = make_pipeline()
    calls, started = [], []
    dependencies = type(node).dependencies

    class Progress(NullProgressSink):
        def on_run_start(self, event):
            started.append((len(calls), event.total_nodes))

    def observe(self):
        calls.append(self)
        return dependencies(self)

    monkeypatch.setattr(type(node), "dependencies", observe)
    node.run(make_sim(), progress=Progress())
    # The Pipeline, two properties and their shared filter.
    assert started == [(1, 4)]


def test_batch_leaf_dispatch_does_not_repeat_validation_walk(monkeypatch):
    node = MassSum()
    dependencies = type(node).dependencies
    calls = []

    def observe(self):
        calls.append(self)
        return dependencies(self)

    with node.batch() as run:
        monkeypatch.setattr(type(node), "dependencies", observe)
        assert run(make_sim()) == 15
        assert run(make_sim()) == 15
    assert len(calls) == 2


def test_batch_never_probes_the_empty_root_cache(monkeypatch):
    node = make_pipeline()
    root = node.to_signature().cache_key()
    get = RuntimeCache.get
    compatible = RuntimeCache.get_compatible
    probes = []
    hits = []

    def observe(self, key):
        probes.append(key[2])
        return get(self, key)

    def observe_child(self, prefix, validator):
        hit = compatible(self, prefix, validator)
        if hit is not None:
            hits.append(hit)
        return hit

    monkeypatch.setattr(RuntimeCache, "get", observe)
    monkeypatch.setattr(RuntimeCache, "get_compatible", observe_child)
    sim = make_sim()
    with node.batch(cache=True) as run:
        value = run(sim)
    assert root not in probes
    assert hits
    assert value == node.run(sim).value


def test_report_methods_keep_builder_options_and_text_without_renderer_aliases():
    result = make_pipeline().run(make_sim())
    for name in ("perf_table", "cache_section", "summary", "pipeline_report"):
        assert not hasattr(ResultRepr, name)
        assert callable(getattr(reports, name))
    assert result.performance == reports.perf_table(result)
    assert result.cache == reports.cache_section(result)
    assert result.report_summary() == reports.summary(result)
    options = dict(show_ids=True, include_trace=True, include_cache=True, max_depth=1, max_children=1)
    assert result.report_pipeline(**options) == reports.pipeline_report(result, **options)
