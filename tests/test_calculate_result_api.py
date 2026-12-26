"""Tests for the consolidated Result reports / diagnostics / observations views."""

from __future__ import annotations

from calculate_helpers import make_pipeline, make_sim

from pynbodyext.calculate.result.views import DiagnosticsView, ObservationsView, ReportsView


def _result():
    return make_pipeline().run(make_sim())


def test_reports_view_is_dict_like() -> None:
    reports = _result().reports
    assert isinstance(reports, ReportsView)
    assert "execution_tree" in reports
    assert set(reports.names()) == set(reports.keys())
    assert reports["cache"] == reports.get("cache")


def test_diagnostics_view_typed_accessors() -> None:
    diagnostics = _result().diagnostics
    assert isinstance(diagnostics, DiagnosticsView)
    assert isinstance(diagnostics.cache(), list)
    assert isinstance(diagnostics.trace(), list)
    assert isinstance(diagnostics.logs(), list)
    assert isinstance(diagnostics.observer(), list)
    assert diagnostics.cache() == diagnostics["cache_events"]


def test_observations_view_lookup() -> None:
    result = _result()
    observations = result.observations
    assert isinstance(observations, ObservationsView)
    root = result.root
    assert observations.of(root) is observations.get(root.node_id)
    # name resolution goes through the owning Result
    assert observations.of("p") is observations.get(root.node_id)
    assert observations.all()
