"""Build the sheet, place its panels in 3D, and check for overlap."""

from itertools import combinations

import numpy as np


# A, B, C, D run counterclockwise from the lower left.
CORNERS = np.array([(0., 0., 0.), (1., 0., 0.), (1., 1., 0.), (0., 1., 0.)])
BOUNDARY = tuple(range(4, 12))
HINGES = [(i, (i + 1) % 4) for i in range(4)]
HINGES += [(i, 4 + 2 * i + ray) for i in range(4) for ray in range(2)]
HINGE_NAMES = ["AB", "BC", "CD", "DA"]
HINGE_NAMES += [f"{v}{ray}" for v in "ABCD" for ray in (3, 4)]


def make_sheet(beta):
    """Place the boundary endpoints 0.6 units along each outward ray."""
    points = list(CORNERS)
    faces = [tuple(range(4))]
    for i, angle in enumerate(np.radians(beta)):
        # The central rays point to the next and previous square corners.
        # Continue counterclockwise from those rays to the two outer rays.
        directions = i * np.pi / 2 + np.array([3 * np.pi / 2, 2 * np.pi]) - angle
        for direction in directions:
            points.append(CORNERS[i] + 0.6 * np.array([
                np.cos(direction), np.sin(direction), 0.
            ]))

        ray3, ray4 = 4 + 2 * i, 5 + 2 * i
        next_corner = (i + 1) % 4
        next_ray3 = 4 + 2 * next_corner
        faces.extend([(i, ray3, ray4), (next_corner, i, ray4, next_ray3)])
    return np.array(points), faces


def rotate(points, start, end, angle):
    """Rotate points by angle about the directed line from start to end."""
    axis = end - start
    axis /= np.linalg.norm(axis)
    relative = points - start
    return (
        start + np.cos(angle) * relative
        + np.sin(angle) * np.cross(axis, relative)
        + (1 - np.cos(angle)) * np.outer(relative @ axis, axis)
    )


def fold_sheet(points, folds):
    """Place every panel and check that the two paths to each corner agree."""
    folded = points.copy()
    max_gap = 0.
    for i in range(4):
        prev_corner, next_corner = (i - 1) % 4, (i + 1) % 4
        center = points[i]
        ray3, ray4 = 4 + 2 * i, 5 + 2 * i
        angle3, angle4 = folds[ray3], folds[ray4]

        # Build the corner triangle on each of its two neighboring edge panels.
        triangle = points[[i, ray3, ray4]]
        from_prev = rotate(triangle, center, points[ray3], angle3)
        from_prev = rotate(from_prev, center, points[prev_corner], folds[prev_corner])
        from_next = rotate(triangle, center, points[ray4], -angle4)
        from_next = rotate(from_next, center, points[next_corner], -folds[i])
        max_gap = max(max_gap, np.max(np.linalg.norm(from_prev - from_next, axis=1)))
        folded[[ray3, ray4]] = from_prev[1:]
    return folded, max_gap


def signed_area_twice(a, b, c):
    first, second = b - a, c - a
    return first[0] * second[1] - first[1] * second[0]


def simple_projection(points, faces, tolerance):
    """Certify an embedding via positive projected triangles and a simple boundary."""
    xy = points[:, :2]
    for face in faces:
        for i in range(1, len(face) - 1):
            if signed_area_twice(*xy[[face[0], face[i], face[i + 1]]]) <= tolerance:
                return False

    edges = list(zip(BOUNDARY, BOUNDARY[1:] + BOUNDARY[:1]))
    for (i, j), (k, l) in combinations(edges, 2):
        if len({i, j, k, l}) < 4:
            continue
        a, b, c, d = xy[[i, j, k, l]]
        if np.any(np.maximum(a, b) < np.minimum(c, d) - tolerance):
            continue
        if np.any(np.maximum(c, d) < np.minimum(a, b) - tolerance):
            continue
        first = np.array([signed_area_twice(a, b, c), signed_area_twice(a, b, d)])
        second = np.array([signed_area_twice(c, d, a), signed_area_twice(c, d, b)])
        # Reject potential intersections, including near-collinear overlaps.
        if not (np.all(first > tolerance) or np.all(first < -tolerance)
                or np.all(second > tolerance) or np.all(second < -tolerance)):
            return False
    return True
