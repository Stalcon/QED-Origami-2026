"""Isolate every geometric height reversal on the six branches of the skew grid."""

import json
from functools import lru_cache
from itertools import combinations, product
from math import atan, degrees, sqrt as real_sqrt
from pathlib import Path

from sympy import Matrix, Poly, QQ, Rational, Symbol, expand, reduced, sqrt, symbols
from sympy.polys.fields import field

K = QQ.algebraic_field(sqrt(3))
F, S = field("s", K)
SQRT3 = F(K.from_sympy(sqrt(3)))
B = 20 * SQRT3 / (60 + SQRT3)
L0, L1 = Rational(26, 25), Rational(109, 100)


def corner_equations():
    # Build the same 60-degree pattern as example_points, with exact coordinates.
    shear = Matrix([[1, Rational(3, 10)], [Rational(1, 5), 1]])
    turn = Matrix([[0, -1], [1, 0]])
    center = [Matrix(p) for p in ((0, 0), (1, 0), (1, 1), (0, 1))]
    points = [shear*p for p in center]
    for i, p in enumerate(center):
        for ray in (Matrix([-sqrt(3), -1]), Matrix([1, -sqrt(3)])):
            points.append(shear*(p + Rational(3, 10)*turn**i*ray))
    # Each strip uses its own cosine and its sine divided by the hinge length.
    angles = symbols("c0:4"), symbols("v0:4")
    ends = []
    lengths = []
    for i, (c, v) in enumerate(zip(*angles)):
        edge = points[(i+1) % 4] - points[i]
        lengths.append(edge.dot(edge))
        strip = []
        for j in (5+2*i, 4+2*((i+1) % 4)):
            p = points[j]
            foot = points[i] + edge*(p-points[i]).dot(edge)/edge.dot(edge)
            r = p-foot
            strip.append((foot+c*r).col_join(Matrix([(r[0]*edge[1]-r[1]*edge[0])*v])))
        ends.append(strip)
    errors = []
    for i in range(4):
        diff = ends[i][0] - ends[i-1][1]
        flat = points[4+2*i]-points[5+2*i]
        errors.append(diff.dot(diff)-flat.dot(flat))
    c,v = angles
    relations = [c[i]**2 + lengths[i]*v[i]**2-1 for i in range(4)]
    # Eliminate squared sines so that the next angle occurs linearly.
    errors = [reduced(expand(e), relations, *v, *c, extension=True)[1] for e in errors]
    return c, v, lengths, ends, errors


def verify_geometry():
    """Derive the same quadratic at each corner in signed half-angle coordinates."""
    c, v, lengths, ends, equations = corner_equations()
    a, b = Symbol("a"), Symbol("b")
    coefficient = 20*sqrt(3)/(60+sqrt(3))
    expected = a*a*b*b + coefficient*(a*a-b*b) + 120*a*b/(60+sqrt(3))
    folds = (a, b, -a, -b)
    for i, error in enumerate(equations):
        denom = 1
        subs = {}
        for j in ((i-1) % 4, i):
            t = folds[j]
            den = 1 + lengths[j]*t*t
            denom *= den
            subs[c[j]] = (2-den)/den
            subs[v[j]] = 2*t/den
        actual = Poly((error.subs(subs)*denom).cancel(), a, b, extension=True).monic()
        if actual != Poly(expected, a, b, domain=actual.domain):
            raise ValueError("A corner failed the quadratic identity.")
        for endpoint in ends[i]:
            if expand(endpoint[2]-141*sqrt(3)*v[i]/500) != 0:
                raise ValueError("Endpoint heights differ from the reduced model.")


def branch_heights():
    a2 = B*(4-S*S)
    gains = {"p": -1/(SQRT3+S), "m": -1/(SQRT3-S)}

    def z(gain, length_squared):
        return gain / (1 + length_squared*a2*gain**2)

    branches = {}
    for i, j in product(gains, repeat=2):
        branches[i+j] = [F.zero, z(1,L0), z(gains[i],L1), z(-1,L0), z(-gains[j],L1)]
    for i, gain in gains.items():
        other = -B*gain**2/(B + a2*gain**2)
        branches["alt_"+i] = [F.zero,z(1,L0),z(gain,L1),z(-other,L0),z(-gain,L1)]
    return branches


@lru_cache(None)
def root_factors(polynomial):
    if not polynomial or polynomial.degree() == 0:
        return ()
    poly = Poly(polynomial.as_expr(), Symbol("s"), domain=K)
    # Conjugate roots give extra cuts; subsequent exact signs discard them.
    return tuple(p for p, _ in poly.norm().factor_list()[1])


def isolators(factors):
    precision = Rational(1, 10**9)
    while True:
        cuts = sorted((lo, hi) for poly in factors
                      for (lo, hi), _ in poly.intervals(inf=0, sup=2, eps=precision)
                      if (lo, hi) not in ((0, 0), (2, 2)))
        edges = [(0, 0), *cuts, (2, 2)]
        if all(left[1] < right[0] for left, right in zip(edges, edges[1:])):
            return edges
        precision /= 100


@lru_cache(None)
def value(poly, x):
    point = K.convert(x)
    result = K.zero
    for coefficient in poly.to_dense():
        result = result * point + coefficient
    return result


def field_sign(v):
    coeffs = v.to_list()
    if not coeffs:
        return 0
    b = coeffs[-1]
    a = coeffs[0] if len(coeffs) == 2 else 0
    # Decide the sign of a*sqrt(3) + b using rational comparisons only.
    if a == 0 or a*b >= 0:
        return 1 if a+b > 0 else -1
    return (1 if a > 0 else -1) * (1 if 3*a*a > b*b else -1)


@lru_cache(None)
def sign_at(curve, x):
    return field_sign(value(curve.numer,x)) * field_sign(value(curve.denom,x))


def active_span(terms, x):
    low = high = terms[0]
    for term in terms[1:]:
        if sign_at(term-low,x) < 0:
            low = term
        if sign_at(term-high,x) > 0:
            high = term
    return high-low


def angle(s):
    b = float(B.as_expr())
    return degrees(2*atan(real_sqrt(float(L0)*b*(4-float(s)**2))))


def count_reversals():
    branches = branch_heights()
    factors = set()
    for heights in branches.values():
        for a,b in combinations(heights,2):
            factors.update(root_factors((a-b).numer))
    initial = isolators(factors)
    pairs = list(combinations(branches,2))
    for left,right in zip(initial,initial[1:]):
        x = Rational(left[1]+right[0],2)
        spans = {k:active_span(v,x) for k,v in branches.items()}
        for a,b in pairs:
            factors.update(root_factors((spans[a]-spans[b]).numer))

    cuts = isolators(factors)
    previous = {}
    events = []
    for left,right in zip(cuts,cuts[1:]):
        x = Rational(left[1]+right[0],2)
        spans = {k:active_span(v,x) for k,v in branches.items()}
        signs = {(a,b):sign_at(spans[a]-spans[b],x) for a,b in pairs}
        exchanges = [pair for pair in pairs if signs[pair]*previous.get(pair,0)<0]
        if exchanges:
            events.append(dict(s_interval=list(map(str,left)), AB_deg=angle(sum(left)/2),
                               reversing_pairs=exchanges))
        previous = signs
    return dict(branches=list(branches), maximum_AB_deg=angle(0), distinct_inputs=len(events),
                pair_reversals=sum(len(e["reversing_pairs"]) for e in events),
                events=events[::-1])


def write_results(folder):
    verify_geometry()
    result = count_reversals()
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "skew_branch_order.json").write_text(json.dumps(result,indent=2)+"\n")
    print(f"Skew grid: {result['pair_reversals']} pair reversals at {result['distinct_inputs']} inputs.")


if __name__ == "__main__":
    write_results(Path("results"))
