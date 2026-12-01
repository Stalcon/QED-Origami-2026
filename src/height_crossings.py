"""Isolate height-order reversals for constant-ratio branches."""

import argparse
from itertools import combinations
from math import atan, degrees, sqrt
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from sympy import Poly, Rational, Symbol, cancel, oo

from .geometry import fold_sheet, make_sheet, simple_projection
from .kinematics import branch_direction, local_multipliers
from .figures import INDIGO, POINT, ZERO_LINE
from .experiment_data import write_csv
from .continuous_contact import contact_pairs, contact_witness, square_points

X = Symbol("x")
H = tuple(map(Rational, ("5/2", "9/2", "17/4", "45/17")))
MODES = ([1, 1, -1, -1], [-1, -1, 1, 1])


EXAMPLES = {
    "symmetric": (3, 3, 3, 3),
    "paired": (2, 2, 3, 3),
    "unbalanced": (2, 2, 2, 3),
    "adjacent_plus": H,
    "opposite_plus": (H[0], H[2], H[1], H[3]),
}


def trajectories(h, signs):
    """Return (numerator, denominator slope) for each elevation divided by q."""
    m = [-value if sign == 1 else 1 / value for value, sign in zip(h, signs)]
    a = [Rational(1)]
    for multiplier in m[1:]:
        a.append(a[-1] / multiplier)
    sine = [(value**2 - 1) / (value**2 + 1) for value in h]
    return [(0, 0)] + [
        (Rational(6, 5) * a[i] * sine[j], a[i]**2)
        for i in range(4) for j in (i, (i + 1) % 4)
    ]


def extrema(terms, x):
    return sorted(terms, key=lambda term: term[0] / (1 + term[1] * x))


def difference_polynomial(modes, x):
    first, second = [extrema(terms, x) for terms in modes]
    gap = sum(sign * n / (1 + d * X) for sign, (n, d) in
              zip((1, -1, -1, 1), (second[-1], second[0], first[-1], first[0])))
    numerator, denominator = cancel(gap).as_numer_denom()
    # All original denominators are positive on x >= 0.
    return Poly(numerator if denominator.subs(X, 0) > 0 else -numerator, X)


def crossings(modes, *, exact_values=False):
    cuts = {Rational(0)}
    for terms in modes:
        for (n, d), (k, e) in combinations(terms, 2):
            slope = n * e - k * d
            if slope and (root := (k - n) / slope) > 0:
                cuts.add(root)
    boundaries = sorted(cuts)
    cells = []
    roots = []
    tied_ranges = []
    for lo, hi in zip(boundaries, boundaries[1:] + [oo]):
        probe = lo + 1 if hi == oo else (lo + hi) / 2
        polynomial = difference_polynomial(modes, probe)
        cells.append(polynomial)
        if polynomial.is_zero:
            if tied_ranges and tied_ranges[-1][1] == lo:
                tied_ranges[-1] = tied_ranges[-1][0], hi
            else:
                tied_ranges.append((lo, hi))
            continue

        # Remove exact endpoint roots. They require the pieces on both sides.
        interior = polynomial
        for endpoint in (lo, hi):
            if endpoint != oo:
                while interior.eval(endpoint) == 0:
                    interior = interior.exquo(Poly(X - endpoint, X))
        if exact_values:
            for value, multiplicity in interior.real_roots(multiple=False, radicals=False):
                if lo < value < hi:
                    roots.append((value, value, multiplicity % 2 == 1, polynomial.degree()))
            continue
        intervals = interior.intervals(eps=Rational("1e-13"), inf=lo,
                                       sup=None if hi == oo else hi)
        for (left, right), multiplicity in intervals:
            roots.append((left, right, multiplicity % 2 == 1, polynomial.degree()))

    for x, left, right in zip(boundaries[1:], cells, cells[1:]):
        if left.is_zero or right.is_zero or right.eval(x) != 0:
            continue
        before = side_sign(left, x, -1)
        after = side_sign(right, x, 1)
        roots.append((x, x, before != after, max(left.degree(), right.degree())))
    return sorted(roots), len(boundaries), tied_ranges


def side_sign(polynomial, x, direction):
    """Sign just to one side of a rational breakpoint."""
    sign = 1
    while polynomial.eval(x) == 0:
        polynomial = polynomial.diff()
        sign *= direction
    return sign * (1 if polynomial.eval(x) > 0 else -1)

def height_gap(modes, theta):
    q = np.tan(theta / 2)
    spans = [np.ptp([float(n) * q / (1 + float(d) * q*q) for n, d in terms])
             for terms in modes]
    return spans[1] - spans[0]


def run_square(folder):
    if H[0] * H[1] != H[2] * H[3]:
        raise ValueError("The selected pattern does not close exactly.")
    modes = [trajectories(H, signs) for signs in MODES]
    roots, cells, tied_ranges = crossings(modes)
    if tied_ranges:
        raise ValueError("The selected example should have only isolated ties.")
    rows = []
    for lo, hi, reverses, degree in roots:
        angle = degrees(2 * atan(sqrt(float((lo + hi) / 2))))
        rows.append(dict(AB_deg=angle, x_lower=str(lo), x_upper=str(hi),
                         reverses=reverses, polynomial_degree=degree))
    beta = np.degrees(2 * np.arctan(np.array(H, dtype=float)) - np.pi / 2)
    points, faces = make_sheet(beta)
    directions = [branch_direction(local_multipliers(beta, np.array(signs)), np.array(signs))
                  for signs in MODES]
    angles = sorted(set(range(180)) | {row["AB_deg"] for row in rows})
    for angle in angles:
        theta = np.radians(angle)
        spans = []
        for signs, direction in zip(MODES, directions):
            q = np.tan(theta / 2)
            shape, residual = fold_sheet(points, 2 * np.arctan(q * direction))
            if residual >= 1e-10:
                raise ValueError(f"Panels fail to join at AB = {angle}° in mode {signs}.")
            spans.append(np.ptp(shape[:, 2]))
            contacts = contact_pairs(shape, faces)
            if contacts:
                raise ValueError(f"Contact at AB = {angle}° in mode {signs}: {contacts}")
        if abs(spans[1] - spans[0] - height_gap(modes, theta)) >= 1e-12:
            raise ValueError(f"Height formulas disagree with reconstruction at AB = {angle}°.")
    folder.mkdir(parents=True, exist_ok=True)
    write_csv(folder / "height_crossings.csv", rows)
    plot(modes, rows, folder)
    print("Sector parameters:", beta)
    print("Cells:", cells, "Ties:", rows, "Contact checks:", 2 * len(angles))


def plot(modes, rows, folder):
    fig, ax = plt.subplots(figsize=(7.2, 4), layout="constrained")
    scan = np.linspace(0, 180, 3601)
    ax.plot(scan, [height_gap(modes, np.radians(t)) for t in scan], color=INDIGO)
    ax.axhline(0, color=ZERO_LINE, linewidth=0.8)
    ax.scatter([row["AB_deg"] for row in rows], [0] * len(rows), color=POINT, zorder=3)
    inset = ax.inset_axes([0.60, 0.62, 0.35, 0.29])
    zoom = np.linspace(129.8, 130.8, 501)
    inset.plot(zoom, [height_gap(modes, np.radians(t)) for t in zoom], color=INDIGO)
    inset.axhline(0, color=ZERO_LINE, linewidth=0.8)
    inset.scatter([row["AB_deg"] for row in rows[-2:]], [0, 0], color=POINT, s=18)
    inset.set_xticks([130, 130.25, 130.5, 130.75])
    inset.tick_params(labelsize=8)
    inset.set_title("Two nearby reversals", fontsize=9)
    ax.set(xlabel="Imposed AB fold (degrees)", ylabel="Span of −−++ minus span of ++−−\n(square-side lengths)")
    fig.savefig(folder / "height_crossings.png", dpi=200)
    plt.close(fig)


def compatible_modes(parameters):
    h = tuple(map(Rational, parameters))
    if len(h) != 4 or any(value <= 1 for value in h):
        raise ValueError("Supply four rational corner parameters greater than one.")

    modes = {}
    for plus in combinations(range(4), 2):
        minus = tuple(i for i in range(4) if i not in plus)
        if h[plus[0]] * h[plus[1]] == h[minus[0]] * h[minus[1]]:
            signs = [1 if i in plus else -1 for i in range(4)]
            label = "".join("+" if sign == 1 else "-" for sign in signs)
            modes[label] = trajectories(h, signs)

    return modes


def compare_square_pair_orders(name, parameters):
    h = tuple(map(Rational, parameters))
    modes = compatible_modes(h)
    for first, second in combinations(modes, 2):
        roots, _, tied_ranges = crossings([modes[first], modes[second]])
        angles = [degrees(2 * atan(sqrt(float((lo + hi) / 2))))
                  for lo, hi, reverses, _ in roots if reverses]
        yield {
            "pattern": name,
            **dict(zip(("h_A", "h_B", "h_C", "h_D"), map(str, h))),
            "first_mode": first,
            "second_mode": second,
            "isolated_ties": len(roots),
            "reversals": len(angles),
            "reversal_AB_deg": " ".join(f"{angle:.6f}" for angle in angles),
            "equal_height_intervals_x": " ".join(f"[{lo},{hi}]" for lo, hi in tied_ranges),
        }


def run_rectangle(output, check_contact):
    parameters = tuple(map(Rational, (20, "5/2", 36, 288)))
    depths = tuple(Rational(n, 4000) for n in (1, 100, 700, 700))
    sides = (2, 1)
    _, faces = make_sheet([60] * 4)
    modes = []
    for label in compatible_modes(parameters):
        signs = [1 if symbol == "+" else -1 for symbol in label]
        points = square_points(parameters, signs, depths, sides)
        flat = np.array([[float(p.eval(0)) for p in vertex[1:]] for vertex in points])
        if not simple_projection(flat, faces, 1e-12):
            raise ValueError("Invalid flat pattern.")
        terms = [(0, 0)]
        for i in range(4):
            w, _, _, z = points[5 + 2*i]
            terms.append((z.nth(1), w.nth(2)))
        modes.append(terms)
        if check_contact:
            witness = contact_witness(parameters, signs, depths, sides)
            if witness:
                raise ValueError(f"Contact on {label}: {witness}")
            print(f"{label} is clear throughout the open fold interval.", flush=True)
    if len(modes) != 2:
        raise ValueError("Expected two compatible modes.")
    roots, _, plateaus = crossings(modes)
    if plateaus or len(roots) != 7 or not all(reverses for _, _, reverses, _ in roots):
        raise ValueError("The seven-reversal count did not reproduce.")
    rows = []
    for lo, hi, _, _ in roots:
        angle = degrees(2 * atan(sqrt(float((lo + hi) / 2))))
        rows.append(dict(x_lower=str(lo), x_upper=str(hi), AB_deg=angle))
    output.parent.mkdir(parents=True, exist_ok=True)
    write_csv(output, rows)
    print(f"Seven isolated reversals saved to {output}")


def write_square_comparisons(output, parameters):
    patterns = {"custom": parameters} if parameters else EXAMPLES
    rows = [row for name, h in patterns.items() for row in compare_square_pair_orders(name, h)]
    if not rows:
        print("No compatible mode pairs for the given pattern.")
        return
    output.parent.mkdir(parents=True, exist_ok=True)
    write_csv(output, rows)
    print(f"Compared {len(rows)} mode pairs. Results saved to {output}.")


ROBUSTNESS_PROBES = tuple(map(Rational, ("1/10", "1/5", "1/2", "2", "47/10", "5")))


def multiply_intervals(u, v):
    products = [a * b for a in u for b in v]
    return min(products), max(products)


def invert_interval(interval):
    lo, hi = interval
    if lo <= 0 <= hi:
        raise ValueError("Cannot invert_interval an interval containing zero.")
    return 1 / hi, 1 / lo


def subtract_intervals(u, v):
    return u[0] - v[1], u[1] - v[0]


def gain_magnitude_bounds(h, signs):
    result = [(Rational(1), Rational(1))]
    for interval, sign in zip(h[1:], signs[1:]):
        result.append(multiply_intervals(result[-1], invert_interval(interval) if sign == 1 else interval))
    return result


def span_bounds(h, unsigned, signs, x):
    sine = [tuple((v*v - 1) / (v*v + 1) for v in interval) for interval in h]
    elevations = [(Rational(0), Rational(0))]
    direction = 1
    for i, (lo, hi) in enumerate(unsigned):
        if i and signs[i] == 1:
            direction *= -1
        # Bound z/q = (6/5) sin(beta) * signed gain / (1 + gain² x).
        gain = lo / (1 + hi*hi*x), hi / (1 + lo*lo*x)
        for j in (i, (i + 1) % 4):
            height = multiply_intervals(multiply_intervals(gain, sine[j]), (Rational(6, 5), Rational(6, 5)))
            elevations.append(height if direction == 1 else (-height[1], -height[0]))
    lower, upper = zip(*elevations)
    return max(lower) - min(upper), max(upper) - min(lower)


def verify_crossing_robustness(radius):
    if radius < 0 or radius >= min(H[:3]) - 1:
        raise ValueError("Choose a nonnegative radius that keeps the inputs above 1.")
    h = [(v - radius, v + radius) for v in H[:3]]
    h.append(multiply_intervals(multiply_intervals(h[0], h[1]), invert_interval(h[2])))
    if any(lo <= 1 for lo, _ in h):
        raise ValueError("The parameter box reaches outside the acute-angle family.")
    if any(max(u[0], v[0]) <= min(u[1], v[1]) for u, v in combinations(h, 2)):
        raise ValueError("The parameter box does not separate all four corner parameters.")
    first, second = [gain_magnitude_bounds(h, signs) for signs in MODES]
    # The sole negative edge in the second mode is CD. Its distinct
    # denominator prevents an interval of identically equal spans.
    unique = second[2]
    other_gains = first + second[:2] + second[3:]
    if any(max(u[0], unique[0]) <= min(u[1], unique[1]) for u in other_gains):
        raise ValueError("The interval for the CD gain overlaps another gain.")
    rows = []
    for i, x in enumerate(ROBUSTNESS_PROBES):
        lo, hi = subtract_intervals(span_bounds(h, second, MODES[1], x),
                          span_bounds(h, first, MODES[0], x))
        expected_sign = 1 if i % 2 == 0 else -1
        if expected_sign * (lo if expected_sign > 0 else hi) <= 0:
            raise ValueError(f"The expected sign could not be verified at x = {x}.")
        rows.append({"radius_in_h": str(radius), "x": str(x),
                     "AB_deg": degrees(2 * atan(sqrt(float(x)))),
                     "gap_over_q_lower": str(lo), "gap_over_q_upper": str(hi)})
    return rows


def write_crossing_robustness(output):
    rows = verify_crossing_robustness(Rational("0.0001"))
    output.parent.mkdir(parents=True, exist_ok=True)
    write_csv(output, rows)
    for row in rows:
        lower = float(Rational(row["gap_over_q_lower"]))
        upper = float(Rational(row["gap_over_q_upper"]))
        print(f'{row["AB_deg"]:.4f}°: [{lower:.8f}, {upper:.8f}]')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="experiment")
    square = commands.add_parser("square", help="reproduce the five-reversal example")
    square.add_argument("--output", type=Path, default=Path("results"))
    compare = commands.add_parser("compare", help="compare compatible square modes")
    compare.add_argument("--h", nargs=4, metavar=("A", "B", "C", "D"),
                         help="corner values of sec(beta) + tan(beta) as rational numbers")
    compare.add_argument("--output", type=Path, default=Path("results/height_comparison.csv"))
    rectangle = commands.add_parser("rectangle", help="reproduce the seven-reversal example")
    rectangle.add_argument("--contact", action="store_true",
                           help="test both branches for continuous contact")
    rectangle.add_argument("--output", type=Path, default=Path("results/rectangular_reversals.csv"))
    robustness = commands.add_parser("robustness", help="verify the nearby five-reversal designs")
    robustness.add_argument("--output", type=Path, default=Path("results/crossing_robustness.csv"))
    args = parser.parse_args()
    if args.experiment == "compare":
        write_square_comparisons(args.output, args.h)
    elif args.experiment == "rectangle":
        run_rectangle(args.output, args.contact)
    elif args.experiment == "robustness":
        write_crossing_robustness(args.output)
    else:
        run_square(args.output if args.experiment else Path("results"))


if __name__ == "__main__":
    main()
