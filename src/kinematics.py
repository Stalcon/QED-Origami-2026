"""Compute compatible folds and branch equilibria."""

from itertools import product

import numpy as np


def local_multipliers(beta, signs):
    """Return t_previous / t_next at each corner, where t = tan(fold / 2)."""
    beta = np.radians(beta)
    # Half-angle form of Feng et al. (2020), equations 9 and 10,
    # with the first two sector angles equal to 90 and 180 - beta.
    h = (1 + np.sin(beta)) / np.cos(beta)
    return np.where(signs == 1, -h, 1 / h)


def balanced_fourth_angle(a, b, c):
    """Solve h(A) h(B) = h(C) h(D) for an acute fourth angle, in degrees."""
    angles = np.asarray([a, b, c])
    if not np.all((angles > 0) & (angles < 90)):
        raise ValueError("Sector parameters must lie between 0 and 90 degrees.")
    x_a, x_b, x_c = np.arcsinh(np.tan(np.radians(angles)))
    x_d = x_a + x_b - x_c
    if x_d <= 0:
        raise ValueError("These three corners have no acute balancing angle at D.")
    return np.degrees(np.arctan(np.sinh(x_d)))


def trace_loop(start_half_angle, multipliers):
    """Pass the starting AB value through A, D, C, and B in order."""
    return start_half_angle * np.cumprod(multipliers[[0, 3, 2, 1]])


def branch_direction(multipliers, signs):
    """Find all 12 half-angle coordinates when t_AB is one."""
    inside = np.ones(4)
    for i in range(1, 4):
        inside[i] = inside[i - 1] / multipliers[i]
    outside = np.column_stack((-signs * inside, signs * np.roll(inside, 1)))
    return np.concatenate((inside, outside.ravel()))


def vertex_constraints(pattern, compatible_modes):
    """A question mark leaves that corner free to use either local mode."""
    rows = []
    for choices in product("?+-", repeat=4):
        matches = [
            mode for mode in compatible_modes
            if all(choice == "?" or choice == sign for choice, sign in zip(choices, mode))
        ]
        rows.append({
            "pattern": pattern,
            "choices_ABCD": "".join(choices),
            "corners_prescribed": 4 - choices.count("?"),
            "branch_count": len(matches),
            "compatible_modes": " ".join(matches),
        })
    return rows


def energy(t, rest):
    stretch = t - rest
    return 0.5 * np.sum(stretch ** 2, axis=-1)


def branch_minimum(direction, rest):
    """Return the minimizing fold coordinate and energy curvature along a branch."""
    curvature = direction @ direction
    position = (direction @ rest) / curvature
    return position, curvature
