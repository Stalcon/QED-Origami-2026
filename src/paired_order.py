"""Height-order classification for equal-depth symmetric and paired equal-length grids."""

from fractions import Fraction
from itertools import combinations

from sympy import Rational

from .height_crossings import compatible_modes, crossings


def paired_events(a, b):
    """Return the exact squared half-angle inputs for h=(a,b,b,a), a != b."""
    m, M = sorted(map(Fraction, (a,b)))
    if not 1 < m < M:
        raise ValueError("Use two distinct corner parameters greater than one.")
    def depth(h):
        return (h*h-1)/(h*h+1)
    if depth(m)*m*(M+1) <= depth(M)*(M+m*m):
        return ()
    x = (depth(M)*M-depth(m)*m)/(depth(m)*m*M*M-depth(M)*M*m*m)
    return x, 1/x


def symmetric_orders():
    """Compare sorted log-distances on every interval between their bisectors."""
    groups = {}
    for plus in combinations(range(4),2):
        exponent = side = 0
        signs = [[0], []]
        for i in range(1,4):
            exponent += -1 if i in plus else 1
            if i in plus:
                side = 1-side
            signs[side].append(exponent)
        label = "".join("+" if i in plus else "-" for i in range(4))
        groups[label] = signs
    exponents = {k for sides in groups.values() for group in sides for k in group}
    cuts = sorted({Fraction(-k-j,2) for k,j in combinations(exponents,2)})
    probes = [cuts[0]-1, *((l+r)/2 for l,r in zip(cuts,cuts[1:])), cuts[-1]+1]
    orders = []
    for t in probes:
        distances = {name: sorted(min(abs(t+k) for k in group) for group in sides)
                     for name,sides in groups.items()}
        row = {}
        for a,b in combinations(groups,2):
            u,v = distances[a], distances[b]
            if (u[0]-v[0])*(u[1]-v[1]) < 0:
                raise ArithmeticError("Distance order does not decide the comparison.")
            row[a,b] = (u < v) - (u > v)
        orders.append(row)
    return {cut: [pair for pair in left if left[pair]*right[pair] < 0]
            for cut,left,right in zip(cuts,orders,orders[1:])}


def verify():
    events = {k:len(v) for k,v in symmetric_orders().items() if v}
    assert events == {Fraction(-1,2):3, Fraction(0):1, Fraction(1,2):3}
    for a,b in ((12,2),(13,2),(14,2),(2,14),(5,3),(3,5),("19/10","11/10")):
        expected = paired_events(a,b)
        modes = compatible_modes([a,b,b,a])
        for first,second in combinations(modes,2):
            roots, _, _ = crossings([modes[first],modes[second]])
            exchanges = [(l,r) for l,r,change,_ in roots if change]
            xs = expected if {first,second} == {"++--","--++"} else ()
            assert len(exchanges) == len(xs)
            assert all(l <= Rational(x) <= r for x,(l,r) in zip(xs,exchanges))
    print("All 15 symmetric comparisons and all six pairs in seven independent grids verified.")


if __name__ == "__main__":
    verify()
