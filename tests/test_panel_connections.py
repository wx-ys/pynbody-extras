"""Connections track the projected footprints of marks on different panels."""

from io import BytesIO

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pytest
from matplotlib.patches import Circle, ConnectionPatch, Rectangle

from pynbodyext import viz
from pynbodyext.plot import panels


@pytest.fixture
def pair():
    fig, (a, b) = plt.subplots(1, 2, figsize=(8, 4))
    image = viz.ImageData(np.ones((6, 6)), extent=(-3, 3, -3, 3), x_units="kpc", y_units="kpc")
    try:
        yield viz.panels({"a": image, "b": image}, axes={"a": a, "b": b}, colorbar=False)
    finally:
        plt.close(fig)


def endpoints(link):
    return link.get_transform().transform(link.get_path().vertices[[0, -1]])


def test_boxes_use_facing_corners_after_rotation_of_the_page_layout(pair):
    a, b = pair.axes.values()
    first = pair["a"].box((-2, 1, -1, 1))
    second = b.add_patch(Rectangle((-1, -2), 2, 3, fill=False))
    links = pair.connect(first, second, color="cyan", linestyle="--", linewidth=1.5)
    assert isinstance(links, tuple) and len(links) == 2
    assert all(isinstance(line, ConnectionPatch) and line in pair.figure.artists for line in links)
    assert links[0].get_linestyle() == "--" and links[1].get_linewidth() == 1.5
    pair.figure.canvas.draw()
    lower, upper = sorted(map(endpoints, links), key=lambda xy: xy[0, 1])
    np.testing.assert_allclose(lower, [a.transData.transform((1, -1)), b.transData.transform((-1, -2))])
    np.testing.assert_allclose(upper, [a.transData.transform((1, 1)), b.transData.transform((-1, 1))])

    a.set_position((0.35, 0.55, 0.25, 0.4))
    b.set_position((0.35, 0.05, 0.25, 0.4))
    a.invert_xaxis()
    b.invert_yaxis()
    first.set_width(4)
    pair.figure.canvas.draw()
    left, right = sorted(map(endpoints, links), key=lambda xy: xy[0, 0])
    np.testing.assert_allclose(left, [a.transData.transform((2, -1)), b.transData.transform((-1, -2))])
    np.testing.assert_allclose(right, [a.transData.transform((-2, -1)), b.transData.transform((1, -2))])
    for line in links:
        line.remove()
    pair.figure.canvas.draw()
    assert not pair.figure.artists


def test_offset_tall_boxes_face_the_gap_between_them(pair):
    """Vertical overlap calls for side-to-side links even with a larger vertical centre offset."""
    a, b = pair.axes.values()
    a.set_position((0.2, 0.1, 0.3, 0.8))
    b.set_position((0.5, 0.1, 0.3, 0.8))
    left = pair["a"].box((2.5, 2.9, -2.5, 1))
    right = pair["b"].box((-2.9, -2.5, -1, 2.5))
    links = pair.connect(left, right)
    pair.figure.canvas.draw()
    for link in links:
        np.testing.assert_allclose(
            endpoints(link)[:, 0], [a.transData.transform((2.9, 0))[0], b.transData.transform((-2.9, 0))[0]]
        )


def check_tangents(links, marks):
    """Each contact lies on the unit disk in patch space and shares an outward normal."""
    normals = []
    for line in links:
        points = endpoints(line)
        direction = points[1] - points[0]
        direction /= np.linalg.norm(direction)
        pair = []
        for mark, point in zip(marks, points, strict=True):
            transform = mark.get_transform()
            local = transform.inverted().transform(point)
            assert np.linalg.norm(local) == pytest.approx(1)
            normal = np.linalg.solve(transform.get_matrix()[:2, :2].T, local)
            normal /= np.linalg.norm(normal)
            assert direction @ normal == pytest.approx(0, abs=1e-8)
            pair.append(normal)
        np.testing.assert_allclose(*pair, atol=1e-8)
        normals.append(pair[0])
    assert not np.allclose(*normals)


def test_tangents_follow_the_projected_circles_and_tight_pdf(pair):
    a, b = pair.axes.values()
    circles = pair["a"].aperture("500 pc"), b.add_patch(Circle((1, 0), 1.5))
    links = pair.connect(*circles)
    pair.figure.canvas.draw()
    check_tangents(links, circles)

    a.set(xlim=(2, -2), aspect="auto")
    b.invert_yaxis()
    circles[1].set_center((0.5, 0.5))
    circles[0].set_radius(0.85)
    pair.figure.set_size_inches(10, 3)
    pair.figure.canvas.draw()
    check_tangents(links, circles)

    draws = []

    def verify_export(event):
        check_tangents(links, circles)
        draws.append(event.renderer)

    canvas = pair.figure.canvas
    cid = canvas.mpl_connect("draw_event", verify_export)
    try:
        pair.figure.savefig(BytesIO(), format="pdf", bbox_inches="tight")
    finally:
        canvas.mpl_disconnect(cid)
    assert draws


def test_temporary_invalid_tangents_and_detached_mark_stop_drawing(pair, monkeypatch):
    circles = pair["a"].aperture(1), pair["b"].aperture(1)
    links = pair.connect(*circles, mode="tangent")
    seen = []
    monkeypatch.setattr(ConnectionPatch, "draw", lambda link, renderer: seen.append(link))
    circles[0].set_radius(50)
    pair.figure.canvas.draw()
    assert not seen
    circles[0].set_radius(1)
    pair.figure.canvas.draw()
    assert tuple(seen) == links
    seen.clear()
    circles[1].remove()
    pair.figure.canvas.draw()
    assert not seen


def test_tall_ellipse_can_have_tangents_even_when_centres_project_inside(pair):
    a, b = pair.axes.values()
    a.set_position((0.2, 0.1, 0.3, 0.8))
    b.set_position((0.5, 0.1, 0.3, 0.8))
    a.set(aspect="auto", xlim=(-60, 60))
    b.set(aspect="auto")
    marks = pair["a"].aperture(2.9, center=(56, 0)), pair["b"].aperture(0.15, center=(-2.8, 2.2))
    links = pair.connect(*marks)
    pair.figure.canvas.draw()
    check_tangents(links, marks)


def test_figure_owns_removable_arrows_in_a_mosaic():
    image = viz.ImageData(np.ones((4, 4)))
    grid = panels.draw({"a": image, "b": image}, mosaic="a;b", colorbar=False)
    try:
        marks = [grid[k].box((1, 2, 1, 2)) for k in "ab"]
        arrows = grid.connect(*marks, mode="corners", arrowstyle="->", mutation_scale=10)
        grid.figure.canvas.draw()
        for arrow in arrows:
            assert arrow.figure is grid.figure
            arrow.remove()
        grid.figure.canvas.draw()
    finally:
        plt.close(grid.figure)


def test_invalid_marks_leave_no_connections(pair):
    fig = pair.figure
    extra = fig.add_axes((0, 0, 0.1, 0.1))
    a, b = pair.axes.values()
    box = a.add_patch(Rectangle((0, 0), 1, 1))
    other = b.add_patch(Rectangle((0, 0), 1, 1))
    circle = b.add_patch(Circle((0, 0), 0.2))
    for mark, mode in (
        (box, "corners"),
        (Rectangle((0, 0), 1, 1), None),
        (extra.add_patch(Rectangle((0, 0), 1, 1)), None),
        (circle, None),
        (b.add_patch(Rectangle((0, 0), 0, 1)), "corners"),
        (other, "tangent"),
        (other, "unknown"),
        (pair["b"].artist, None),
    ):
        with pytest.raises(ValueError):
            pair.connect(box, mark, mode=mode)
    large = a.add_patch(Circle((0, 0), 50))
    with pytest.raises(ValueError):
        pair.connect(large, circle, mode="tangent")
    with pytest.raises(ValueError):
        pair.connect(box, other, arrowstyle="invalid")
    assert not fig.artists
