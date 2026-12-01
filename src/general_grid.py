"""Find rigid configurations at a prescribed AB fold on a four-vertex loop."""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

from .experiment_data import write_csv
from .geometry import make_sheet


class UndeterminedHinge(ValueError):
    """One corner equation leaves the next hinge free."""


class FourVertexGrid:
    """A central quadrilateral with two ordered outer endpoints at each corner."""

    def __init__(self, points):
        points = np.asarray(points, dtype=float)
        if points.shape != (12, 2) or not np.isfinite(points).all():
            raise ValueError("Supply twelve finite planar points in the documented order.")
        extent = np.linalg.norm(np.ptp(points, axis=0))
        if extent == 0:
            raise ValueError("The crease pattern must have nonzero size.")
        self.scale = extent
        self.origin = np.array([*points[0], 0.0])
        points = (points - points[0]) / extent
        points = np.column_stack((points, np.zeros(12)))

        self.centers = points[:4]
        edges = np.roll(self.centers, -1, axis=0) - self.centers
        lengths = np.linalg.norm(edges, axis=1)
        if np.any(lengths < 1e-12):
            raise ValueError("The four center edges must have nonzero length.")
        axes = edges / lengths[:, None]

        # Edge AB carries A4 and B3, BC carries B4 and C3, and so on.
        self.outer = points[np.array([[5, 6], [7, 8], [9, 10], [11, 4]])]
        offsets = self.outer - self.centers[:, None]
        self.projected = self.centers[:, None] + (
            np.sum(offsets * axes[:, None], axis=2)[..., None] * axes[:, None]
        )
        self.radial = self.outer - self.projected
        self.vertical = np.cross(self.radial, axes[:, None])
        corners = self.outer[:, 0] - np.roll(self.outer[:, 1], 1, axis=0)
        self.corner_lengths_squared = np.sum(corners**2, axis=1)

    def edge_points(self, edge, angle):
        return (self.projected[edge] + np.cos(angle) * self.radial[edge]
                + np.sin(angle) * self.vertical[edge])

    def next_angles(self, corner, previous_angle, tolerance):
        previous = self.edge_points((corner - 1) % 4, previous_angle)[1]
        separation = self.projected[corner, 0] - previous
        radial = self.radial[corner, 0]
        vertical = self.vertical[corner, 0]
        cosine = 2 * separation @ radial
        sine = 2 * separation @ vertical
        target = self.corner_lengths_squared[corner] - separation @ separation - radial @ radial
        amplitude = np.hypot(cosine, sine)
        if amplitude <= tolerance:
            if abs(target) <= tolerance:
                raise UndeterminedHinge(f"The equation at {'ABCD'[corner]} leaves a hinge free.")
            return []
        if abs(target) > amplitude + tolerance:
            return []
        offset = np.arccos(np.clip(target / amplitude, -1, 1))
        phase = np.arctan2(sine, cosine)
        angles = [(angle + np.pi) % (2 * np.pi) - np.pi
                  for angle in (phase - offset, phase + offset)]
        distance = abs((angles[0] - angles[1] + np.pi) % (2 * np.pi) - np.pi)
        return angles[:1] if distance <= tolerance else angles

    def configurations(self, ab_degrees, tolerance=1e-10):
        """Return compatible point configurations and any unresolved free-angle cases."""
        paths = [("", [np.radians(ab_degrees)])]
        unresolved = set()
        for corner in (1, 2, 3):
            extended = []
            for label, angles in paths:
                try:
                    choices = self.next_angles(corner, angles[-1], tolerance)
                except UndeterminedHinge as error:
                    unresolved.add(str(error))
                    continue
                for side, angle in enumerate(choices):
                    # A double solution marks a merger of the two local choices.
                    suffix = "0" if len(choices) == 1 else "-+"[side]
                    extended.append((label + suffix, [*angles, angle]))
            paths = extended

        configurations = []
        for label, angles in paths:
            state = self.placement(np.degrees(angles))
            if state["max_corner_error"] <= tolerance:
                state["corner_choices_BCD"] = label
                configurations.append(state)
        return {"AB_deg": ab_degrees, "configurations": configurations,
                "unresolved": sorted(unresolved)}

    def placement(self, edge_folds_deg):
        """Evaluate the four closure equations and height for supplied hinge angles."""
        placed = np.array([self.edge_points(edge, angle)
                           for edge, angle in enumerate(np.radians(edge_folds_deg))])
        corners = placed[:, 0] - np.roll(placed[:, 1], 1, axis=0)
        errors = np.sum(corners**2, axis=1) - self.corner_lengths_squared
        outer = np.column_stack((np.roll(placed[:, 1], 1, axis=0), placed[:, 0]))
        folded = np.vstack((self.centers, outer.reshape(8, 3))) * self.scale + self.origin
        return {
            "edge_folds_deg": list(edge_folds_deg),
            "max_corner_error": float(np.max(np.abs(errors))),
            "height_span": float(np.ptp(folded[:, 2])),
            "points": folded.tolist(),
        }


def example_points(name):
    if name == "straight":
        return [
            [0, 0], [1, 0], [1, 1], [0, 1],
            [-1, 0], [0, -1], [1, -1], [2, 0],
            [2, 1], [1, 2], [0, 2], [-1, 1],
        ]
    points = make_sheet([60] * 4)[0][:, :2]
    if name == "skew":
        return points @ np.array([[1.0, 0.2], [0.3, 1.0]])
    return points


def compare_straight_paths(reversals):
    """Return checks at the analytically known ties and between them."""
    if reversals < 1:
        raise ValueError("Choose at least one reversal.")

    grid = FourVertexGrid(example_points("straight"))
    reference_height = np.sin(np.pi / 3)
    amplitude = 0.05
    rows = []

    # Even indices lie at zeros of the sine; odd indices lie halfway between.
    for step in range(2 * (reversals + 1) + 1):
        fraction = step / (2 * (reversals + 1))
        ab = 20 + 10 * fraction
        offset = amplitude * np.sin(np.pi * step / 2)
        cd = -np.degrees(np.arcsin(reference_height - np.sin(np.radians(ab)) + offset))
        first = grid.placement([ab, 0, 60, 0])
        second = grid.placement([ab, 0, cd, 0])
        gap = second["height_span"] - first["height_span"]
        if max(first["max_corner_error"], second["max_corner_error"]) > 1e-10:
            raise ValueError(f"Paths fail to close at AB = {ab}°.")
        if not np.isclose(gap, offset, rtol=0, atol=1e-12):
            raise ValueError(f"Reconstructed height gap disagrees at AB = {ab}°.")

        rows.append({
            "ab_deg": ab,
            "second_cd_deg": cd,
            "first_height": first["height_span"],
            "second_height": second["height_span"],
            "height_gap": gap,
            "interior_reversal": step % 2 == 0 and 0 < fraction < 1,
        })
    return rows


def run_straight_reversals(argv):
    parser = argparse.ArgumentParser(description="Check prescribed reversals in the straight grid.")
    parser.add_argument("--reversals", type=int, default=20)
    parser.add_argument("--output", type=Path, default=Path("results/straight_reversals.csv"))
    args = parser.parse_args(argv)
    if args.reversals < 1:
        parser.error("--reversals must be positive.")
    rows = compare_straight_paths(args.reversals)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    write_csv(args.output, rows)
    print(f"Verified {args.reversals} interior reversals. Results saved to {args.output}.")


def main():
    if sys.argv[1:2] == ["straight-reversals"]:
        return run_straight_reversals(sys.argv[2:])
    parser = argparse.ArgumentParser(description=__doc__)
    patterns = parser.add_mutually_exclusive_group()
    patterns.add_argument("--pattern", type=Path, help="JSON array of twelve planar points")
    patterns.add_argument("--example", choices=("square", "skew", "straight"), default="square")
    inputs = parser.add_mutually_exclusive_group()
    inputs.add_argument("--folds", type=float, nargs="+", help="AB angles to search")
    inputs.add_argument("--check", type=float, nargs=4, metavar=("AB", "BC", "CD", "DA"),
                        help="evaluate a supplied configuration, even at a singular input")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    angles = args.check or args.folds or [10, 30, 60, 90]
    if not all(-180 <= angle <= 180 for angle in angles):
        parser.error("Input folds must lie between -180 and 180 degrees.")
    points = json.loads(args.pattern.read_text()) if args.pattern else example_points(args.example)
    grid = FourVertexGrid(points)
    states = grid.placement(angles) if args.check else [grid.configurations(angle) for angle in angles]
    result = json.dumps(states, indent=2)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(result + "\n")
    else:
        print(result)


if __name__ == "__main__":
    main()
