"""Decide whether a closed nine-panel grid attains a target height at a fixed AB fold."""

import argparse
import json
from fractions import Fraction
from pathlib import Path

import z3


def rational(value):
    value = Fraction(str(value))
    return z3.RealVal(f"{value.numerator}/{value.denominator}")


def check_height(points, half_angle, height):
    """Coordinates, tan(AB/2), and span are exact rational numbers."""
    if len(points) != 12 or any(len(point) != 2 for point in points):
        raise ValueError("Supply the twelve planar points in A, B, C, D, A3, A4, ... order.")
    points = [tuple(Fraction(str(v)) for v in point) for point in points]
    solver = z3.SolverFor("QF_NRA")
    heights = [z3.RealVal(0)]
    ends = []
    for i in range(4):
        a = points[i]
        b = points[(i + 1) % 4]
        dx, dy = b[0] - a[0], b[1] - a[1]
        length_sq = dx*dx + dy*dy
        if not length_sq:
            raise ValueError("Central hinges must have positive length.")
        c, s = z3.Reals(f"cos_{i} sin_over_length_{i}")
        solver.add(c*c + rational(length_sq)*s*s == 1)
        if i == 0:
            if str(half_angle) == "inf":
                solver.add(c == -1, s == 0)
            else:
                q = Fraction(str(half_angle))
                solver.add(c == rational((1-q*q)/(1+q*q)))
                solver.add(s > 0 if q > 0 else s < 0 if q < 0 else s == 0)
        strip = []
        for j in (5 + 2*i, 4 + 2*((i+1) % 4)):
            x, y = points[j]
            t = ((x-a[0])*dx + (y-a[1])*dy) / length_sq
            px, py = a[0]+t*dx, a[1]+t*dy
            z = rational((x-px)*dy - (y-py)*dx)*s
            strip.append((rational(px)+rational(x-px)*c, rational(py)+rational(y-py)*c, z))
            heights.append(z)
        ends.append(strip)
    for i in range(4):
        flat_a, flat_b = points[4+2*i:6+2*i]
        distance_sq = sum((a-b)**2 for a, b in zip(flat_a, flat_b))
        p, q = ends[i-1][1], ends[i][0]
        solver.add(sum((a-b)**2 for a, b in zip(p, q)) == rational(distance_sq))
    top, bottom = z3.Reals("top bottom")
    for z in heights:
        solver.add(bottom <= z, z <= top)
    solver.add(z3.Or([top == z for z in heights]), z3.Or([bottom == z for z in heights]))
    solver.add(top-bottom == rational(height))
    status = solver.check()
    if status == z3.unknown:
        raise RuntimeError(solver.reason_unknown())
    return status == z3.sat


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pattern", type=Path, help="twelve rational coordinate pairs (default: unit straight grid)")
    parser.add_argument("--half-angle", required=True, help="rational tan(AB/2), or inf for 180 degrees")
    parser.add_argument("--height", nargs="+", required=True, help="target vertical spans")
    args = parser.parse_args()
    if args.pattern:
        points = json.loads(args.pattern.read_text(), parse_float=str)
    else:
        from .general_grid import example_points
        points = example_points("straight")
    for target in args.height:
        print(target, "attainable" if check_height(points, args.half_angle, target) else "unattainable")


if __name__ == "__main__":
    main()
