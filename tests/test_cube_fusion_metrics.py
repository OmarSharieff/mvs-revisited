"""Check the cube-scoring helpers on shapes whose answers are known."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "code"))

import numpy as np
from compare_cube_surfaces import (
    HALF,
    cube_distance,
    face_components,
    sample_surface,
    score_mesh,
)


def box_mesh(half):
    """A closed cube mesh with half side `half`: 8 corners, 12 triangles."""
    corners = np.array(
        [[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)], float
    ) * half
    faces = np.array([
        [0, 1, 3], [0, 3, 2],   # x = -half
        [4, 6, 7], [4, 7, 5],   # x = +half
        [0, 4, 5], [0, 5, 1],   # y = -half
        [2, 3, 7], [2, 7, 6],   # y = +half
        [0, 2, 6], [0, 6, 4],   # z = -half
        [1, 5, 7], [1, 7, 3],   # z = +half
    ])
    return corners, faces


def all_face_points(step=0.005):
    """Reference points spread over all six faces of the true cube."""
    ticks = np.arange(-HALF + step / 2, HALF, step)
    a, b = [g.ravel() for g in np.meshgrid(ticks, ticks)]
    points = []
    for axis in range(3):
        for sign in (-1, 1):
            p = np.zeros((len(a), 3))
            p[:, axis] = sign * HALF
            p[:, [k for k in range(3) if k != axis]] = np.c_[a, b]
            points.append(p)
    return np.vstack(points)


def test_distance_on_surface_and_outside():
    on_surface = np.array([[HALF, 0, 0], [0.01, -HALF, 0.02], [HALF] * 3])
    np.testing.assert_allclose(cube_distance(on_surface), 0, atol=1e-12)

    # 10 mm outside a face, and 10 mm inside it.
    off_face = np.array([[HALF + 0.010, 0, 0], [0, 0, HALF - 0.010]])
    np.testing.assert_allclose(cube_distance(off_face), 0.010, atol=1e-12)


def test_exact_cube_scores_perfectly():
    vertices, faces = box_mesh(HALF)
    rng = np.random.default_rng(0)
    scores = score_mesh(vertices, faces, all_face_points(), rng)
    assert scores["accuracy90_mm"] < 1e-9
    assert scores["completeness_pct"] == 100
    assert scores["pieces"] == 1
    assert scores["floating_area_pct"] == 0


def test_cube_grown_by_3_mm_has_3_mm_error():
    vertices, faces = box_mesh(HALF + 0.003)
    samples = sample_surface(vertices, faces, 20_000,
                             np.random.default_rng(0))
    # Samples are 3 mm out, except in the thin strips past the true edges
    # where they are a little farther, so the median is exactly 3 mm.
    median_mm = 1000 * np.median(cube_distance(samples))
    np.testing.assert_allclose(median_mm, 3, atol=1e-6)


def test_two_separate_triangles_are_two_pieces():
    faces = np.array([[0, 1, 2], [3, 4, 5]])
    labels = face_components(faces, vertex_count=6)
    assert len(np.unique(labels)) == 2
