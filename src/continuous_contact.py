"""Check panel contact at individual folds and along continuous branches."""

from functools import lru_cache
from itertools import combinations

import numpy as np
from scipy.optimize import linprog
from sympy import Poly, Rational, Symbol

from .geometry import make_sheet


def forbidden_contact(points, first, second):
    first_points = points[list(first)]
    second_points = points[list(second)]
    # Disjoint coordinate ranges rule out contact before solving the LP.
    padding = 1e-8
    if (np.any(first_points.max(axis=0) + padding < second_points.min(axis=0))
            or np.any(second_points.max(axis=0) + padding < first_points.min(axis=0))):
        return False

    # Two triangles meet if convex combinations of their vertices coincide.
    # Maximize the weight on vertices outside their allowed common edge or point.
    shared = set(first) & set(second)
    cost = [-float(i not in shared) for i in (*first,*second)]
    equations = np.vstack((
        np.c_[first_points.T, -second_points.T],
        [1, 1, 1, 0, 0, 0],
        [0, 0, 0, 1, 1, 1],
    ))
    result = linprog(
        cost, A_eq=equations, b_eq=[0, 0, 0, 1, 1], bounds=(0, None),
        method="highs", options={"primal_feasibility_tolerance": 1e-9},
    )
    if result.status == 2:
        return False
    if not result.success:
        raise RuntimeError(result.message)
    return -result.fun > 1e-7


def contact_pairs(points, faces):
    """Return panel pairs that meet outside their shared edge or vertex."""
    triangles = [
        (index, (face[0], face[j], face[j + 1]))
        for index, face in enumerate(faces)
        for j in range(1, len(face) - 1)
    ]
    return sorted({
        (i, j) for (i, first), (j, second) in combinations(triangles, 2)
        if i != j and forbidden_contact(points, first, second)
    })


def square_points(h, signs, depths=None, sides=(1, 1)):
    """Homogeneous coordinates in q with positive denominators for every vertex."""
    q = Symbol("q")
    width, height = sides
    corners = [(0, 0), (width, 0), (width, height), (0, height)]
    axes = [(1, 0), (0, 1), (-1, 0), (0, -1)]
    points = [[1, x, y, 0] for x, y in corners]
    m = [-v if sign == 1 else 1/v for v, sign in zip(h, signs)]
    a = [Rational(1)]
    for v in m[1:]:
        a.append(a[-1]/v)
    for i, (x, y) in enumerate(corners):
        sn, cs = (h[i]**2-1)/(h[i]**2+1), 2*h[i]/(h[i]**2+1)
        for edge, rx, ry in (((i-1)%4, -sn, -cs), (i, cs, -sn)):
            for _ in range(i):
                rx, ry = -ry, rx
            length = Rational(3,5) if depths is None else depths[edge]/sn
            rx, ry = length*rx, length*ry
            dx, dy = axes[edge]
            along = rx*dx + ry*dy
            u = a[edge]*q
            w = 1+u*u
            points.append([w, (x+along*dx)*w+(rx-along*dx)*(1-u*u),
                           (y+along*dy)*w+(ry-along*dy)*(1-u*u), 2*u*(rx*dy-ry*dx)])
    return [[Poly(entry,q) for entry in point] for point in points]


def contact_witness(h, signs, depths=None, sides=(1, 1)):
    import z3

    points = square_points(h, signs, depths, sides)
    rows = range(4)
    q = z3.Real("q")

    @lru_cache(None)
    def minor(vertices, axes):
        if len(vertices) == 1:
            return points[vertices[0]][axes[0]]
        return sum((-1)**i * points[v][axes[0]] *
                   minor(vertices[:i]+vertices[i+1:], axes[1:]) for i,v in enumerate(vertices))

    @lru_cache(None)
    def expression(poly):
        _, integers = poly.clear_denoms(convert=True)
        answer = z3.IntVal(0)
        for coefficient in integers.all_coeffs():
            answer = answer*q + int(coefficient)
        return z3.simplify(answer)

    @lru_cache(None)
    def intersects(left, right):
        vertices = left + right
        n = len(vertices)
        solver = z3.SolverFor("QF_NRA")
        solver.add(q > 0)
        # A minimal intersection gives a signed dependence unique up to scale.
        # All n-by-n minors vanish; signed cofactors give its coefficients.
        for axes in combinations(rows, n):
            solver.add(expression(minor(vertices, axes)) == 0)
        patterns = []
        for axes in combinations(rows, n-1):
            weights = []
            for i in range(n):
                cofactor = expression(minor(vertices[:i]+vertices[i+1:], axes))
                weights.append((-1)**(i + (i >= len(left))) * cofactor)
            patterns.extend(z3.And([sign*w > 0 for w in weights]) for sign in (-1,1))
        solver.add(z3.Or(patterns))
        result = solver.check()
        if result == z3.unknown:
            raise RuntimeError(solver.reason_unknown())
        return str(solver.model()[q]) if result == z3.sat else None

    _, faces = make_sheet([60]*4)  # Only the fixed connectivity is used here.
    for face_a, face_b in combinations(faces, 2):
        for i in range(1, len(face_a)-1):
            for j in range(1, len(face_b)-1):
                first = sorted((face_a[0], face_a[i], face_a[i+1]))
                second = sorted((face_b[0], face_b[j], face_b[j+1]))
                for n in range(1,4):
                    for left in combinations(first,n):
                        for k in range(1,min(3,5-n)+1):
                            for right in combinations(second,k):
                                if set(left).isdisjoint(right):
                                    witness = intersects(left,right)
                                    if witness:
                                        return left, right, witness
    return None


if __name__ == "__main__":
    from .height_crossings import H, MODES

    for signs in MODES:
        print(signs, contact_witness(H, signs) or "clear for all q > 0", flush=True)
