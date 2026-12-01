"""Count isolated height reversals, grouping simultaneous exchanges across modes."""

import argparse
import json
from collections import defaultdict
from itertools import combinations
from math import atan, degrees, sqrt
from pathlib import Path

import numpy as np
from sympy import Rational

from .branch_bounds import pair_family
from .general_grid import FourVertexGrid, example_points
from .height_crossings import EXAMPLES, compatible_modes, crossings


def exact_order(modes, *, grid_hypotheses=False):
    events = defaultdict(list)
    pairs = []
    for first, second in combinations(modes, 2):
        roots, _, plateaus = crossings([modes[first], modes[second]], exact_values=True)
        reversals = [x for x, _, changes, _ in roots if changes]
        for x in reversals:
            events[x].append([first, second])
        bounds = {}
        if grid_hypotheses:
            family, bound = pair_family(modes[first], modes[second])
            if len(reversals) > bound:
                raise ArithmeticError(f"Reversal count exceeds the {family} bound.")
            bounds = dict(branch_family=family, family_upper_bound=bound)
        pairs.append(dict(**bounds, modes=[first, second], reversals=len(reversals),
                          isolated_touches=len(roots) - len(reversals),
                          tied_intervals_x=[[str(a), str(b)] for a, b in plateaus]))
    return dict(modes=list(modes), pair_comparisons=pairs,
                pair_reversals=sum(map(len, events.values())), distinct_inputs=len(events),
                events=[dict(x=str(x), AB_deg=degrees(2 * atan(sqrt(float(x)))), pairs=events[x])
                        for x in sorted(events)])


def sampled_slices(grid, inputs):
    for angle in inputs:
        result = grid.configurations(angle)
        heights = {s["corner_choices_BCD"]: s["height_span"] for s in result["configurations"]}
        merged = {label for label in heights if "0" in label}
        yield angle, heights, result["unresolved"], merged


def supplied_slices(grid, paths):
    """Read named paths sampled at the same increasing AB angles."""
    previous_angle = None
    for sample in paths:
        angle = float(sample["AB_deg"])
        if not np.isfinite(angle) or (previous_angle is not None and angle <= previous_angle):
            raise ValueError("Path samples need finite, strictly increasing AB angles.")
        previous_angle = angle
        heights = {}
        for label, other_angles in sample["modes"].items():
            folds = [angle, *other_angles]
            if len(folds) != 4 or not np.isfinite(folds).all():
                raise ValueError(f"Supply three finite angles at {angle} for {label}.")
            state = grid.placement(folds)
            if state["max_corner_error"] > 1e-10:
                raise ValueError(f"Corner closure failed at {angle} for {label}.")
            heights[label] = state["height_span"]
        yield angle, heights, [], set()


def sample_order(grid, samples):
    previous = {}
    events = []
    slices = []
    for angle, heights, unresolved, merged in samples:
        slices.append(dict(AB_deg=angle, heights=heights, unresolved=unresolved))
        current = {}
        for a, b in combinations(sorted(heights), 2):
            if a in merged or b in merged:
                continue
            gap = heights[b] - heights[a]
            sign = int(np.sign(gap)) if abs(gap) > 1e-9 * grid.scale else 0
            last = previous.get((a, b))
            if sign:
                if last and last[1] != sign:
                    events.append(dict(pair=[a, b], AB_bracket_deg=[last[0], angle]))
                current[a, b] = angle, sign
            elif last:
                current[a, b] = last
        previous = current
    return dict(method="sampled order changes between recurring labels",
                observed_pair_changes=len(events), brackets=events, samples=slices)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--h", nargs=4, help="exact rational square corner parameters")
    group.add_argument("--branches", type=Path, help="JSON map of constant-ratio branch terms")
    group.add_argument("--pattern", type=Path, help="JSON array of twelve flat coordinates")
    group.add_argument("--example", choices=["skew", "square", "straight"])
    parser.add_argument("--paths", type=Path, help="named path samples for a coordinate pattern")
    parser.add_argument("--sweep", nargs=3, metavar=("START", "END", "SAMPLES"),
                        help="coordinate solver input angles in degrees and number of samples")
    parser.add_argument("--output", type=Path, default=Path("results/mode_order.json"))
    args = parser.parse_args(argv)
    if args.pattern or args.example:
        start, end, count = args.sweep or ("1", "179", "179")
        if not 0 < float(start) < float(end) < 180 or int(count) < 2:
            parser.error("Use 0 < START < END < 180 and at least two samples.")
        points = json.loads(args.pattern.read_text()) if args.pattern else example_points(args.example)
        grid = FourVertexGrid(points)
        if args.paths and args.sweep:
            parser.error("--paths supplies its own input angles")
        samples = (supplied_slices(grid, json.loads(args.paths.read_text())) if args.paths else
                   sampled_slices(grid, np.linspace(float(start), float(end), int(count))))
        data = sample_order(grid, samples)
    elif args.sweep or args.paths:
        parser.error("--sweep and --paths require a coordinate pattern or example")
    elif args.branches:
        branches = {}
        for name, terms in json.loads(args.branches.read_text()).items():
            values = [(Rational(n), Rational(b)) for n, b in terms]
            if any(b < 0 for _, b in values):
                parser.error("Denominator slopes must be nonnegative.")
            branches[name] = [(0, 0), *values]
        data = exact_order(branches)
    else:
        examples = {"custom": args.h} if args.h else EXAMPLES
        data = {name: exact_order(compatible_modes(h), grid_hypotheses=True) for name, h in examples.items()}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(data, indent=2) + "\n")


if __name__ == "__main__":
    main()
