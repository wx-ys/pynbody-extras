"""Verify catalogue, history and data-product documentation against simulated observations."""

import doctest
import inspect
import re
from dataclasses import fields
from operator import attrgetter

import pytest
from test_arepo import _write
from test_assembly import TIMES, branch_table, tracks  # noqa: F401
from test_event_windows import (
    TIMES as CLOCK,
    branches,  # noqa: F401
)
from test_evolution_events import histories, links  # noqa: F401
from test_spin_flips import history  # noqa: F401
from test_track_environment import medium, targets

from pynbodyext import properties as p, sublink

ENTRIES = """
particle_membership crossmatch_catalogues stratified_sample neighbour_environment
neighbour_density periodic_correlation mass_function align_results
assembly_history spin_flips particle_trajectories trajectory_environment
threshold_crossings event_windows sample_at_extrema chunked_profile inspect_arepo
power_spectrum write_fields lightcone_shells
zoom_contamination map_tracer_parents external_matches match_controls NeighbourDensity
CenterOffset stripping_pressure SatelliteEnvironment orbit_environment neighbour_red_fraction
conditional_percentiles star_forming_sequence stack_profiles stack_results first_infall ParticleSample
phase_residence merger_changes stack_events quenching_events ParticleExtrema ConditionalDistribution
iter_particle_chunks iter_hdf5_particles ChunkedProfile iter_arepo_particles write_product read_product
iter_product_chunks reduce_product write_fits PowerSpectrum sky_coordinates read_fields lightcone_projection
ParticleMembership.clean ParticleTrajectories.recycling_events SubLinkTree SubLinkTree.read SubLinkTree.descendant
SubLinkTree.progenitors SubLinkTree.main_branch SubLinkTree.mergers SubLinkTree.ancestors
""".split()

RECORDS = """
ParticleMembership ZoomContamination TracerParent CataloguePair CatalogueMatches StratifiedSample
ControlMatch NeighbourEnvironment PeriodicCorrelation NeighbourRedFraction MassFunction
ConditionalPercentiles StarFormingSequence ProfileStack AlignedResults ResultStack FirstCrossing
AssemblyHistory InfallHistory SpinChange RecyclingEvent ParticleTrajectories TrajectoryEnvironment
EvolutionEvent EventWindow EventStack ArepoSnapshot SubLinkNode
""".split()


@pytest.mark.parametrize("name", ENTRIES + RECORDS)
def test_reference_matches_signature_and_example(name, request, tmp_path):
    obj = attrgetter(name)(sublink if name.startswith("SubLink") else p)
    doc = inspect.cleandoc(obj.__doc__ or "")
    summary, *blocks = re.split(r"^([\w ]+)\n-+\n", doc, flags=re.MULTILINE)
    sections = dict(zip(blocks[::2], blocks[1::2], strict=True))
    assert summary.splitlines()[0].endswith(".")
    assert {"Notes", "See Also", "Examples"} <= sections.keys()
    if name in RECORDS:
        expected = [field.name for field in fields(obj)]
        heading = "Attributes"
    else:
        expected = [arg for arg in inspect.signature(obj).parameters if arg != "self"]
        heading = "Parameters"
        assert sections.get("Returns", sections.get("Yields", "")).strip()
    assert re.findall(r"^(\w+) : .+\n    \S", sections[heading], re.MULTILINE) == expected
    env = {"folder": tmp_path}
    if name in {"assembly_history", "FirstCrossing", "AssemblyHistory"}:
        env.update(branch=request.getfixturevalue("branch_table"), times=TIMES)
    if name in {"spin_flips", "SpinChange"}:
        env.update(spins=request.getfixturevalue("history")[0])
    if name in {
        "threshold_crossings",
        "event_windows",
        "merger_changes",
        "stack_events",
        "EvolutionEvent",
        "EventWindow",
        "EventStack",
    }:
        table, tree, *_ = request.getfixturevalue("histories")
        env.update(history_table=table, tree=tree)
    if name == "quenching_events":
        env.update(activity=request.getfixturevalue("branches")[0], clock=CLOCK)
    if name in {"first_infall", "InfallHistory"}:
        env.update(infall=tracks([10, 8, 4, 3, 2]), times=TIMES)
    if name in {"RecyclingEvent", "ParticleTrajectories.recycling_events"}:
        env.update(track=tracks([2, 10, 11, 4, 3]), times=TIMES)
    if name in {
        "particle_trajectories",
        "trajectory_environment",
        "phase_residence",
        "orbit_environment",
        "CenterOffset",
        "NeighbourDensity",
        "SatelliteEnvironment",
        "ParticleSample",
        "ParticleExtrema",
        "ConditionalDistribution",
        "ChunkedProfile",
        "PowerSpectrum",
        "ParticleTrajectories",
        "TrajectoryEnvironment",
    }:
        env.update(frame=targets(x=[0], ids=[1]), gas=medium())
    if name in {"inspect_arepo", "iter_arepo_particles", "iter_hdf5_particles", "ArepoSnapshot"}:
        env["snapshot"] = tmp_path / "snap_001.hdf5"
        _write(env["snapshot"])
    example = doctest.DocTestParser().get_doctest(doc, env, name, inspect.getfile(obj), 0)
    assert ">>> assert " in sections["Examples"]
    result = doctest.DocTestRunner().run(example)
    assert result.failed == 0 and result.attempted == len(example.examples)
