"""Follow measured galaxies, preserving branch gaps and simulation coordinates."""

import numpy as np
import pytest
from pynbody.array import SimArray
from test_branch_study import branch
from test_particle_trajectories import snapshot
from test_sublink import columns
from test_viz_timeline import origin, scene, transfer

from pynbodyext import Database, viz
from pynbodyext.calculate import Bin1D, Bin3D
from pynbodyext.properties import CenPos
from pynbodyext.properties.trajectories import ParticleSample, particle_trajectories
from pynbodyext.sublink import SubLinkTree
from pynbodyext.viz.tracking import GalaxyTrack


def sublink(**kwargs):
    kwargs.setdefault("times", {99: "40 Myr", 97: SimArray(np.float32(20), "Myr"), 96: 0.01})
    kwargs.setdefault("centers", {(96, 7): SimArray([9500, 0, 0], "pc"), (97, 8): (0.5, 0, 0), (99, 7): (1.5, 0, 0)})
    return GalaxyTrack.from_sublink(SubLinkTree.read(columns()), (99, 7), **kwargs)


def test_tracks_the_main_branch_with_explicit_units_and_periodicity():
    assert viz.GalaxyTrack is GalaxyTrack
    track = sublink(boxsize="10 kpc")
    assert track.snapshots == (96, 97, 99)
    assert track.ids == (7, 8, 7)
    assert track.reasons == (None, None, None)
    np.testing.assert_allclose(track.times.in_units("Myr"), [10, 20, 40])
    np.testing.assert_allclose(track.centers.in_units("pc")[:, 0], [9500, 10500, 11500])
    assert [s.snapshots for s in track.segments(max_snapshot_gap=1)] == [(96, 97), (99,)]
    assert sublink().centers[1, 0] == pytest.approx(0.5)
    track.centers[:] = -1
    track.times[:] = -1
    path = track.path(origin(), offset=("1 kpc", 0, 0))
    assert isinstance(path, viz.CameraPath)
    np.testing.assert_allclose([cam.center[0] for cam in path], [10.5, 11.5, 12.5])


def test_unwrap_tracks_periodic_voronoi_images_at_exact_measurements_only():
    track = sublink(boxsize="10 kpc")
    sources = {
        s: viz.VoronoiData.from_fields([[x, 0, 0], [x + 1, 0, 0]], rho=[3.0, 1.0], boxsize=10)
        for s, x in zip(track.snapshots, (9.5, 0.5, 1.5), strict=True)
    }
    view = viz.Camera((0, 0, 0), (0, 0, 1), 0.5, 2, 3)
    timeline = track.timeline(view, sources, times=(f"{t} Myr" for t in (10, 15, 20, 25, 40)))
    measured = list(viz.observe_timeline(timeline, viz.view(view).integral("rho", name="column")))
    assert len(measured) == 3
    for (sample, result), center in zip(measured, track.centers, strict=True):
        np.testing.assert_allclose(sample.camera.center, center)
        np.testing.assert_allclose(result.image("column").data, 6)


def test_skipped_numbers_and_explicitly_missing_targets_are_distinct():
    track = sublink(centers={(96, 7): (8, 2, 0), (99, 7): (0, 1, 0)}, times={96: 1, 99: 3})
    assert track.snapshots == (96, 97, 99)
    assert track.reasons == (None, "missing_center", None)
    assert np.isnan(track.times[1])
    assert np.isnan(track.centers[1]).all()
    assert [s.snapshots for s in track.segments()] == [(96,), (99,)]
    with pytest.raises(ValueError, match="max_snapshot_gap"):
        track.segments(max_snapshot_gap=True)


def test_tracking_uses_keyframes_and_original_volume_schedule_with_lazy_loaders():
    track = sublink(centers=lambda key: {96: [-1, 0, 0], 97: [0, 0, 0], 99: [1, 0, 0]}[key[0]])
    loaded = []

    def load(number):
        loaded.append(number)
        return scene(number)

    sources = {snap: lambda i=i: load(i) for i, snap in enumerate(track.snapshots)}
    timeline = track.timeline(origin(), sources, times=SimArray([10, 15, 20, 25, 40], "Myr"))
    assert isinstance(timeline, viz.CameraTimeline)
    assert [sample.source_indices for sample in timeline] == [(0, 0), (0, 1), (1, 1), (1, 2), (2, 2)]
    np.testing.assert_allclose([sample.camera.center[0] for sample in timeline], [-1, -0.5, 0, 0.25, 1])
    assert not loaded
    frames = list(timeline.render(transfer()))
    assert loaded == [0, 1, 2] and len(frames) == 5
    smooth = track.timeline(origin(), sources, dissolve_frames=7, easing="smooth")
    np.testing.assert_allclose(smooth.times.in_units("Myr"), np.arange(10, 41, 5))
    assert list(smooth)[3].camera.center[0] == pytest.approx(0.15625)


def test_perspective_auto_positions_target_and_allows_a_new_view_axis():
    camera = viz.Camera.perspective((8, 9, 0), (0, 0, 1), 30, 8, 4, near=1)
    track = sublink()
    for cam, xyz in zip(track.path(camera), track.centers, strict=True):
        np.testing.assert_allclose(cam.center + cam.normal * 5, xyz)
        assert cam.near == 1 and cam.resolution == camera.resolution
    for cam in track.path(camera, offset=[0, -5, 0], look_at=True):
        np.testing.assert_allclose(cam.normal, [0, 1, 0], atol=1e-14)


@pytest.mark.parametrize("lens", [viz.Camera.panorama, viz.Camera.fisheye])
def test_wide_lenses_keep_their_geometry_on_the_interpolated_follow_path(lens):
    camera = lens((0, 0, 0), (0, 0, 1), 8, (6, 4), near=0.5)
    path = sublink(boxsize=10).path(camera, frames=7)
    assert all(cam.projection == camera.projection and cam.near == 0.5 for cam in path)
    np.testing.assert_allclose(path[1].center, [10, 0, -4.5])


def test_real_study_and_detached_timeline_preserve_gaps_and_pinned_volumes(tmp_path, monkeypatch):
    with Database(tmp_path / "db") as db:
        tree = branch(db, tmp_path)
        cube = Bin3D(*(Bin1D(k, 0, 12, 4) for k in "xyz"))
        volume = viz.grid(cube, key="mass.sum.density")
        study = tree.study(calculations={"center": CenPos(mode="com"), "volume": volume})
        times = {93: 1, 99: 3}
        pending = GalaxyTrack.from_study(study, times=times)
        assert not pending.segments() and not db.runs
        table = study.run()
        for source in (study, table, table.timeline):
            track = GalaxyTrack.from_study(source, times=times, volume="volume")
            assert track.reasons == (None, "unknown_membership", "unregistered_subhalo", "unbound_catalogue", None)
            assert track.refs[0] == table.timeline.cell((93, 8), "center").ref
            assert track.volume_refs[-1] == table.timeline.cell((99, 7), "volume").ref
            np.testing.assert_allclose(track.centers[[0, 4]], [[2, 3, 4], [2, 3, 4]], rtol=1e-5)
            assert np.isnan(track.centers[1:4]).all()
            with pytest.raises(ValueError, match="segments"):
                track.path(origin())
        first, last = track.segments()
        assert first.snapshots == (93,) and last.snapshots == (99,)
        fetch = db.fetch
        fetched = []

        def read(ref):
            fetched.append(ref)
            return fetch(ref)

        monkeypatch.setattr(db, "fetch", read)
        timeline = last.timeline(origin(), db=db)
        assert len(timeline) == 1 and not fetched
        ((sample, loaded),) = timeline.snapshots()
        assert fetched == [last.volume_refs[0]]
        assert isinstance(loaded.source, viz.VolumeData)
        np.testing.assert_allclose(sample.camera.center, [2, 3, 4], rtol=1e-5)
        receipt = last.volume_refs[0].record_ref
        with pytest.raises(ValueError, match="db"):
            last.timeline(origin(), {99: receipt})
        ((_, second),) = last.timeline(origin(), {99: receipt}, db=db).snapshots()
        np.testing.assert_allclose(loaded.source["values"], second.source["values"])


def test_particle_identity_and_missing_tracers_never_bridge_or_unwrap_across_gaps():
    high = 2**64 - 1
    sample = ParticleSample([high, 5, high])
    traces = particle_trajectories(
        {
            1: sample(snapshot(9, ids=(high, 5)).gas),
            2: None,
            3: sample(snapshot(1).gas),
            4: sample(snapshot(1, ids=(high, 5)).gas),
        }
    )
    track = GalaxyTrack.from_particles(traces, np.uint64(high), times={1: 2, 4: 5}, boxsize=[10, 10, 10])
    assert track.ids == (high,) * 4
    assert track.reasons == (None, "missing", "particle_absent", None)
    assert [part.centers[0, 0] for part in track.segments()] == [9, 1]
    with pytest.raises(KeyError):
        GalaxyTrack.from_particles(traces, 77, times={})
    with pytest.raises(ValueError, match="segments"):
        track.timeline(origin(), {})


def test_bad_measurements_are_not_treated_as_missing():
    for point in ([1, 2], [1, np.nan, 2], np.ma.array([1, 2, 3], mask=[0, 0, 1])):
        with pytest.raises(ValueError):
            sublink(centers={(96, 7): point})
    with pytest.raises(ValueError, match="time"):
        sublink(times={96: 1, 97: 2})
    with pytest.raises(ValueError, match="time"):
        sublink(times={96: 1, 97: 1, 99: 2})
    with pytest.raises(ValueError, match="boxsize"):
        sublink(boxsize=[1, 0, 1])
    with pytest.raises(ValueError, match="snapshot"):
        sublink().timeline(origin(), {96: scene(0)})
    with pytest.raises(ValueError, match="db"):
        sublink().timeline(origin())
