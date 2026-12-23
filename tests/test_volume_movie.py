"""Test the movie example without requiring an external video encoder."""

import numpy as np

from pynbodyext.imaging.volume import Camera, CameraPath, TransferFunction, VoronoiVolume


def test_ordered_movie_frames_keep_orientation_in_parallel():
    from examples.animate_volume import movie_frames

    cam = Camera([0, 0, 0], [0, 0, 1], (3, 2), 2, (6, 4))
    path = CameraPath.orbit(cam, 7, axis=[1, 0, 0])
    scene = VoronoiVolume([[0, 1, 0], [0, -1, 0]], values=[1, 0])
    tf = TransferFunction().constant(color="red", weight_field="values", reference=1)
    sequential = list(movie_frames(scene, path, tf, workers=1))
    parallel = list(movie_frames(scene, path, tf, workers=3))
    assert len(parallel) == len(sequential) == 7
    assert parallel[0].shape == (4, 6, 3)
    assert parallel[0].dtype == np.uint8
    assert parallel[0][0, 0, 0] > parallel[0][-1, 0, 0]
    np.testing.assert_array_equal(sequential, parallel)
