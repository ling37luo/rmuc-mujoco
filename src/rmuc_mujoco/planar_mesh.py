"""Remove mesh vertices inside flat patches without moving any rendered point.

A vertex can go when it and every neighbour touch only faces of one plane
(within ``tolerance``) and it lies inside the mesh, away from open borders.
It is collapsed onto a neighbour, so the faces that change all lie in that
plane and still cover the vertex's old fan.  Every vertex that stays either
touches only faces of its plane or touches exactly the faces it did, so the
normals MuJoCo averages from the faces do not change, and texture coordinates
that are affine in x and y do not change either.  Faces must face +z: their
projection on the xy plane is then a plane triangulation, in which a collapse
is valid when every replacement triangle keeps its orientation.

Replacement triangles stay short.  MuJoCo bounds each mesh geom by a sphere
around its vertices and sizes the scene, and with it the shadow map, from
those spheres; triangles across a whole floor would let one chunk of a split
mesh reach over the field and enlarge the scene.
"""

from __future__ import annotations

import numpy as np


PLANE_TOLERANCE_M = 1.0e-6
MAX_EDGE_M = 1.0
# Replacement triangles flatter than this (twice the xy area over the squared
# longest xy edge) are refused; only near-collinear triples fail.
MINIMUM_SHAPE = 1.0e-6


def simplify_flat_patches(
    points: np.ndarray,
    faces: np.ndarray,
    *,
    tolerance: float = PLANE_TOLERANCE_M,
    max_edge: float = MAX_EDGE_M,
) -> tuple[np.ndarray, np.ndarray]:
    """Indices of the vertices kept and the faces over them, renumbered.

    ``points`` are vertex positions (n x 3) and ``faces`` counter-clockwise
    triangles (m x 3) facing +z.  Surviving faces keep their order, and no
    replacement triangle has an xy edge longer than ``max_edge``.
    """

    points = np.asarray(points, dtype=np.float64)
    faces = np.asarray(faces, dtype=np.int64)
    if faces.ndim != 2 or faces.shape[1] != 3 or not len(faces):
        raise ValueError("faces must be a non-empty list of triangles")
    normals = np.cross(
        points[faces[:, 1]] - points[faces[:, 0]], points[faces[:, 2]] - points[faces[:, 0]]
    )
    if np.any(normals[:, 2] <= 0.0):
        raise ValueError("every face must have positive area facing +z")
    unit = normals / np.linalg.norm(normals, axis=1)[:, None]

    edges = np.sort(np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]]), axis=1)
    owners = np.tile(np.arange(len(faces)), 3)
    unique, inverse, counts = np.unique(edges, axis=0, return_inverse=True, return_counts=True)
    inverse = inverse.ravel()
    # Vertices on an open or non-manifold edge stay; refined seams of the
    # livery count as open because their midpoints are not shared.
    border = np.zeros(len(points), dtype=bool)
    border[unique[counts != 2].ravel()] = True

    order = np.argsort(inverse, kind="stable")
    paired = counts[inverse[order]] == 2
    pair_owners = owners[order][paired].reshape(-1, 2)
    region = _plane_regions(points, faces, unit, pair_owners, tolerance)

    corner_regions = np.repeat(region, 3)
    lowest = np.full(len(points), len(faces), dtype=np.int64)
    highest = np.full(len(points), -1, dtype=np.int64)
    np.minimum.at(lowest, faces.ravel(), corner_regions)
    np.maximum.at(highest, faces.ravel(), corner_regions)
    plane = np.where(lowest == highest, highest, -1)
    mixed = (plane[unique[:, 0]] != plane[unique[:, 1]]) | (plane[unique[:, 0]] < 0)
    unsettled = np.zeros(len(points), dtype=bool)
    unsettled[unique[mixed].ravel()] = True
    removable = (plane >= 0) & ~border & ~unsettled

    triangles = faces.tolist()
    alive = [True] * len(triangles)
    incident: list[set[int]] = [set() for _ in range(len(points))]
    for index, triangle in enumerate(triangles):
        for vertex in triangle:
            incident[vertex].add(index)
    xs = points[:, 0].tolist()
    ys = points[:, 1].tolist()
    longest_allowed = max_edge * max_edge

    def shape(a: int, b: int, c: int) -> float:
        abx, aby = xs[b] - xs[a], ys[b] - ys[a]
        acx, acy = xs[c] - xs[a], ys[c] - ys[a]
        bcx, bcy = xs[c] - xs[b], ys[c] - ys[b]
        longest = max(abx * abx + aby * aby, acx * acx + acy * acy, bcx * bcx + bcy * bcy)
        if longest > longest_allowed:
            return 0.0
        return (abx * acy - aby * acx) / longest

    def ring(vertex: int) -> set[int]:
        return {other for face in incident[vertex] for other in triangles[face]} - {vertex}

    def collapse(vertex: int) -> bool:
        fan = sorted(incident[vertex])
        around = ring(vertex)
        best, best_shape = -1, MINIMUM_SHAPE
        for target in sorted(around):
            shared = [face for face in fan if target in triangles[face]]
            if len(shared) != 2:
                continue
            opposite = {other for face in shared for other in triangles[face]} - {vertex, target}
            if around & ring(target) != opposite:
                continue
            worst = np.inf
            for face in fan:
                if face in shared:
                    continue
                a, b, c = (target if other == vertex else other for other in triangles[face])
                worst = min(worst, shape(a, b, c))
                if worst <= best_shape:
                    break
            if worst > best_shape:
                best, best_shape = target, worst
        if best < 0:
            return False
        for face in fan:
            triangle = triangles[face]
            if best in triangle:
                alive[face] = False
                for other in triangle:
                    incident[other].discard(face)
            else:
                triangles[face] = [best if other == vertex else other for other in triangle]
                incident[best].add(face)
        incident[vertex].clear()
        return True

    candidates = np.flatnonzero(removable).tolist()
    while candidates:
        remaining = [vertex for vertex in candidates if not collapse(vertex)]
        if len(remaining) == len(candidates):
            break
        candidates = remaining

    kept = np.flatnonzero([bool(faces_at) for faces_at in incident])
    renumber = np.full(len(points), -1, dtype=np.int64)
    renumber[kept] = np.arange(len(kept))
    result = renumber[np.asarray([t for t, live in zip(triangles, alive) if live])]
    # The simplified faces must still tile the same xy area.
    before = _doubled_xy_area(points, faces)
    after = _doubled_xy_area(points[kept], result)
    if np.any(after <= 0.0) or not np.isclose(after.sum(), before.sum(), rtol=1e-9, atol=0.0):
        raise RuntimeError("flat-patch simplification changed the covered area")
    return kept, result


def _doubled_xy_area(points: np.ndarray, faces: np.ndarray) -> np.ndarray:
    a, b, c = (points[faces[:, index], :2] for index in range(3))
    return (b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (b[:, 1] - a[:, 1]) * (c[:, 0] - a[:, 0])


def _plane_regions(
    points: np.ndarray,
    faces: np.ndarray,
    unit: np.ndarray,
    pairs: np.ndarray,
    tolerance: float,
) -> np.ndarray:
    """Group edge-connected faces whose corners lie within ``tolerance`` of one plane."""

    neighbours: list[list[int]] = [[] for _ in range(len(faces))]
    for first, second in pairs.tolist():
        neighbours[first].append(second)
        neighbours[second].append(first)
    corners = points[faces]
    region = np.full(len(faces), -1, dtype=np.int64)
    areas = np.linalg.norm(
        np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0]), axis=1
    )
    for seed in np.argsort(-areas, kind="stable").tolist():
        if region[seed] >= 0:
            continue
        normal = unit[seed]
        offset = float(normal @ corners[seed, 0])
        region[seed] = seed
        stack = [seed]
        while stack:
            face = stack.pop()
            for other in neighbours[face]:
                if (
                    region[other] < 0
                    and float(unit[other] @ normal) > 0.999
                    and float(np.max(np.abs(corners[other] @ normal - offset))) <= tolerance
                ):
                    region[other] = seed
                    stack.append(other)
    return region


__all__ = ["MAX_EDGE_M", "PLANE_TOLERANCE_M", "simplify_flat_patches"]
