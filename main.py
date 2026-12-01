"""Run the rigid origami experiment on a 2x2 grid of crease vertices."""

import argparse
import sys
from itertools import product
from pathlib import Path

import numpy as np

from src.experiment_data import PATTERNS, write_csv
from src.figures import draw_branch_thresholds, draw_sensitivity, save_grid_figures
from src.general_grid import FourVertexGrid
from src.geometry import HINGE_NAMES, fold_sheet, make_sheet, simple_projection
from src.kinematics import (
    branch_direction,
    branch_minimum,
    energy,
    local_multipliers,
    trace_loop,
    vertex_constraints,
)

REST = np.array([0.65] + [0.] * 11)
TOLERANCE = 1e-10
PROBE_FOLD_DEG = 10.0
IMPOSED_FOLDS_DEG = (10.0, 38.0, 83.0, 131.0)


def run_experiment(output, patterns=PATTERNS, imposed_folds_deg=IMPOSED_FOLDS_DEG):
    mode_rows, state_rows = [], []
    constraint_rows = []
    response_rows = []
    probe_half_angle = np.tan(np.radians(PROBE_FOLD_DEG) / 2)
    for name, beta in patterns.items():
        points, _ = make_sheet(beta)
        grid = FourVertexGrid(points[:, :2])
        compatible_modes = []
        smallest_error = float("inf")

        for modes in product((1, -1), repeat=4):
            signs = np.array(modes)
            labels = "".join("+" if sign == 1 else "-" for sign in modes)
            multipliers = local_multipliers(beta, signs)
            loop_product = np.prod(multipliers)
            error = abs(loop_product - 1)
            compatible = error < TOLERANCE
            traced_folds = np.degrees(2 * np.arctan(trace_loop(probe_half_angle, multipliers)))
            mode_rows.append({
                "pattern": name, **dict(zip(("beta_A", "beta_B", "beta_C", "beta_D"), beta)),
                "mode": labels, "loop_product": loop_product,
                "loop_error": error, "compatible": compatible,
                "start_AB_deg": PROBE_FOLD_DEG,
                **dict(zip(("trace_DA_deg", "trace_CD_deg", "trace_BC_deg",
                            "returned_AB_deg"), traced_folds)),
                "AB_mismatch_deg": abs(traced_folds[-1] - PROBE_FOLD_DEG),
            })
            smallest_error = min(smallest_error, error)
            if not compatible:
                continue

            compatible_modes.append(labels)
            direction = branch_direction(multipliers, signs)
            for imposed_fold in imposed_folds_deg:
                imposed_q = np.tan(np.radians(imposed_fold) / 2)
                imposed_folds = 2 * np.arctan(imposed_q * direction)
                shape, gap = fold_sheet(points, imposed_folds)
                if gap > TOLERANCE:
                    raise ValueError(f"Panels do not meet for {name}, mode {labels}.")
                fold_degrees = np.degrees(imposed_folds)
                response_rows.append({
                    "pattern": name, "mode": labels, "imposed_AB_deg": imposed_fold,
                    "height_span": np.ptp(shape[:, 2]),
                    **dict(zip(HINGE_NAMES, fold_degrees)),
                })
            q, curvature = branch_minimum(direction, REST)
            folds = 2 * np.arctan(q * direction)
            _, gap = fold_sheet(points, folds)
            if gap > TOLERANCE:
                raise ValueError(f"Panels do not meet for {name}, mode {labels}.")
            state_rows.append({
                "pattern": name, "mode": labels,
                "reference_fold_deg": np.degrees(folds[0]),
                "energy": energy(q * direction, REST), "energy_curvature": curvature,
                **dict(zip(HINGE_NAMES, np.degrees(folds))),
            })
        # Check the reported square examples against the coordinate solver.
        if name in ("symmetric", "paired_change", "one_corner_change"):
            for angle in imposed_folds_deg:
                if angle not in IMPOSED_FOLDS_DEG:
                    continue
                expected = sorted(row["height_span"] for row in response_rows
                                  if row["pattern"] == name and row["imposed_AB_deg"] == angle)
                solution = grid.configurations(angle)
                actual = sorted(state["height_span"] for state in solution["configurations"])
                if solution["unresolved"] or len(expected) != len(actual) or not np.allclose(
                    expected, actual, rtol=0, atol=1e-8
                ):
                    raise ValueError(f"Coordinate solver disagrees for {name} at {angle}°.")

        constraint_rows.extend(vertex_constraints(name, compatible_modes))
        print(f"{name}: {len(compatible_modes)}/16 modes close, "
              f"smallest |P - 1| = {smallest_error:.6g}")

    write_csv(output / "vertex_constraints.csv", constraint_rows)
    write_csv(output / "loop_checks.csv", mode_rows)
    write_csv(output / "fold_responses.csv", response_rows)
    write_csv(output / "equilibria.csv", state_rows)


def main():
    if sys.argv[1:2] == ["branch-results"]:
        from src import convex_reversals, paired_order, skew_branch_order
        parser = argparse.ArgumentParser(description="Verify the convex, paired and skew branch results.")
        parser.add_argument("--output", type=Path, default=Path("results"))
        folder = parser.parse_args(sys.argv[2:]).output
        convex_reversals.write_results(folder)
        paired_order.verify()
        skew_branch_order.write_results(folder)
        draw_branch_thresholds(folder)
        return
    if sys.argv[1:2] == ["height-order"]:
        from src.mode_order import main as compare_order
        return compare_order(sys.argv[2:])
    parser = argparse.ArgumentParser(description=__doc__,
                                     epilog="Use height-order to compare modes or branch-results to verify the main new results.")
    parser.add_argument("--output", type=Path, default=Path("results"))
    parser.add_argument("--beta", type=float, nargs=4, metavar=("A", "B", "C", "D"),
                        help="add a pattern with four acute sector parameters in degrees")
    parser.add_argument("--folds", type=float, nargs="+", default=IMPOSED_FOLDS_DEG,
                        help="signed imposed AB angles in degrees")
    args = parser.parse_args()
    patterns = PATTERNS.copy()
    if args.beta:
        if not all(0 < angle < 90 for angle in args.beta):
            parser.error("--beta requires four angles strictly between 0 and 90 degrees")
        points, faces = make_sheet(args.beta)
        if not simple_projection(points, faces, TOLERANCE):
            parser.error("the chosen sector angles do not yield a valid flat mesh for this boundary")
        patterns["custom"] = args.beta
    if not all(-180 < angle < 180 for angle in args.folds):
        parser.error("--folds requires angles strictly between -180 and 180 degrees")
    args.output.mkdir(parents=True, exist_ok=True)
    run_experiment(args.output, patterns, args.folds)
    save_grid_figures(args.output)
    draw_sensitivity(args.output, PATTERNS["inverse_design"])
    print(f"Saved tables and figures to {args.output}")


if __name__ == "__main__":
    main()
