"""Exercise the example through the installed Python and an actual worker pipe."""

import subprocess
import sys

import numpy as np

from pynbodyext import viz


def test_particle_figure_and_pipe(tmp_path):
    script = [sys.executable, "-X", "utf8", "examples/particle_observations.py"]
    path = tmp_path / "particle.png"
    subprocess.run([*script, "--resolution", "32", "--output", str(path)], timeout=90, check=True)
    assert path.read_bytes().startswith(b"\x89PNG")
    with subprocess.Popen([*script, "--serve"], stdin=subprocess.PIPE, stdout=subprocess.PIPE) as worker:
        try:
            source = viz.RemoteParticles(worker.stdout, worker.stdin)
            camera = viz.Camera([0, 0, 0], [0, 0, 1], 20, 12, (32, 24))
            image = source.preview(camera, exposure=1e-6, min_radius_px=1.0)
            cold = source.preview(camera, exposure=1e-6, min_radius_px=1.0, cuts={"temp": (1.0, 1e5)})
            assert image.shape == (24, 32, 3) and np.max(image) > 0
            assert np.all(image >= cold) and np.any(image > cold)
        finally:
            worker.stdin.close()
            worker.wait(timeout=30)
        assert worker.returncode == 0
