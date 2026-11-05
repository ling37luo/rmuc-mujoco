"""Flat patches lose interior vertices; the surface, its outline and its normals stay."""

from __future__ import annotations

import numpy as np
import pytest

from rmuc_mujoco.planar_mesh import simplify_flat_patches


def _grid(cells: int, height) -> tuple[np.ndarray, np.ndarray]:
    axis = np.linspace(0.0, 1.0, cells + 1)
    x, y = (values.ravel() for values in np.meshgrid(axis, axis))
    points = np.column_stack((x, y, height(x, y)))
    faces = []
    for row in range(cells):
        for column in range(cells):
            a = row * (cells + 1) + column
            faces += [(a, a + 1, a + cells + 2), (a, a + cells + 2, a + cells + 1)]
    return points, np.asarray(faces)


def _vertex_normals(points: np.ndarray, faces: np.ndarray) -> np.ndarray:
    """Area-weighted face normals averaged at each vertex."""

    face_normals = np.cross(
        points[faces[:, 1]] - points[faces[:, 0]], points[faces[:, 2]] - points[faces[:, 0]]
    )
    normals = np.zeros_like(points)
    for corner in range(3):
        np.add.at(normals, faces[:, corner], face_normals)
    with np.errstate(invalid="ignore"):  # unused vertices have no normal
        return normals / np.linalg.norm(normals, axis=1, keepdims=True)


def _heights(points: np.ndarray, faces: np.ndarray, samples: np.ndarray) -> np.ndarray:
    """The surface height above each sample, NaN where no face covers it."""

    result = np.full(len(samples), np.nan)
    a, b, c = (points[faces[:, corner]] for corner in range(3))
    for index, (x, y) in enumerate(samples):
        weights = []
        for start, end in ((b, c), (c, a), (a, b)):
            weights.append(
                (end[:, 0] - start[:, 0]) * (y - start[:, 1])
                - (end[:, 1] - start[:, 1]) * (x - start[:, 0])
            )
        weights = np.stack(weights, axis=1)
        inside = np.flatnonzero(np.all(weights >= -1e-12, axis=1))
        if len(inside):
            face = inside[0]
            share = weights[face] / weights[face].sum()
            result[index] = share @ np.array([a[face, 2], b[face, 2], c[face, 2]])
    return result


def _ramp_with_a_curved_corner(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    return 0.1 * x + np.where((x > 0.55) & (y > 0.55), 0.3 * (x - 0.55) * (y - 0.55), 0.0)


def test_flat_patches_lose_interior_vertices_and_keep_the_surface() -> None:
    points, faces = _grid(20, _ramp_with_a_curved_corner)
    hole = np.all(
        np.isin(
            faces,
            np.flatnonzero(
                (np.abs(points[:, 0] - 0.3) < 0.08) & (np.abs(points[:, 1] - 0.3) < 0.08)
            ),
        ),
        axis=1,
    )
    faces = faces[~hole]  # an omitted patch keeps its outline

    kept, result = simplify_flat_patches(points, faces)

    assert len(result) < len(faces) / 2
    simplified = points[kept]
    np.testing.assert_allclose(
        _vertex_normals(simplified, result), _vertex_normals(points, faces)[kept], atol=1e-12
    )
    samples = np.random.default_rng(0).uniform(0.0, 1.0, size=(400, 2))
    np.testing.assert_allclose(
        _heights(simplified, result, samples), _heights(points, faces, samples), atol=1e-12
    )
    assert np.isnan(_heights(simplified, result, np.asarray([[0.3, 0.3]])))[0]
    # Replacement triangles stay short.
    _kept, short = simplify_flat_patches(points, faces, max_edge=0.12)
    edges = np.concatenate([short[:, [0, 1]], short[:, [1, 2]], short[:, [2, 0]]])
    lengths = np.linalg.norm(
        points[_kept][edges[:, 0], :2] - points[_kept][edges[:, 1], :2], axis=1
    )
    original = np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]])
    assert (
        lengths.max()
        <= max(
            0.12,
            np.linalg.norm(points[original[:, 0], :2] - points[original[:, 1], :2], axis=1).max(),
        )
        + 1e-12
    )
    assert len(result) < len(short) < len(faces)
    # The curved corner keeps every face.
    corner = {
        tuple(map(tuple, points[face]))
        for face in faces
        if points[face, 0].min() > 0.6 and points[face, 1].min() > 0.6
    }
    assert corner <= {tuple(map(tuple, simplified[face])) for face in result}


def test_a_surface_without_flat_patches_is_unchanged() -> None:
    points, faces = _grid(6, lambda x, y: x * x + x * y + y * y)

    kept, result = simplify_flat_patches(points, faces)

    assert kept.tolist() == list(range(len(points)))
    assert result.tolist() == faces.tolist()


def test_faces_must_face_upward() -> None:
    points, faces = _grid(2, lambda x, y: 0.0 * x)

    with pytest.raises(ValueError, match="facing \\+z"):
        simplify_flat_patches(points, faces[:, ::-1])
