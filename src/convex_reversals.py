"""Certify an attainable gain pair and count every isolated geometric height reversal."""

from dataclasses import dataclass
from itertools import product
from math import atan, ceil, degrees, sqrt
from pathlib import Path
import json

from mpmath import iv
from sympy import Rational

@dataclass(frozen=True)
class Design:
    first: tuple
    second: tuple  # None marks the CD gain determined by the angle sum.
    cd_bounds: tuple
    depths: tuple
    probes: tuple


DESIGNS = {
    8: Design((1,90,-1000,"-1/1350"), (1,"1/75",None,-790),
              ("0.00090269715","0.00090269718"), (1,"33/500","67/500","71/500"),
              ("0.0006","0.0018","0.007","0.17","7","86","220","470","1600")),
    10: Design((1,-22,"-1/8","1/56"), (1,"-2/51",None,"37/2"),
               ("3.005735372","3.005735375"), (1,"5.52","1.785","5.58"),
               ("0.025","0.11","0.316","0.6","0.94","1.03","1.26","2.3","5","15","60")),
}


def interval(value):
    r = Rational(value)
    return iv.mpf(int(r.p))/int(r.q)


def direction(gains):
    return [gains[i-1]/g for i,g in enumerate(gains)]


def gain_pair(design, t):
    return ([interval(item) for item in design.first],
            [t if item is None else interval(item) for item in design.second])


def angle_sum_sine(design,t):
    a,b = map(direction, gain_pair(design,t))
    real,imag = interval(1),interval(0)
    for p,n in zip(a,b):
        cosine = -(1+p*n)/(p+n)
        if not (-0.1 < cosine < 0.1):
            raise ValueError("Angle is outside the required neighborhood of 90 degrees.")
        sine = iv.sqrt(1-cosine**2)
        real,imag = real*cosine-imag*sine, imag*cosine+real*sine
    return imag


def verify_panel_clearance(design, box):
    """Bound every moving face by the edge or vertex that carries it."""
    pair = gain_pair(design,box)
    corners = []
    turns = []
    radii = []
    depths = [interval(d)/100 for d in design.depths]
    for i,(p,n) in enumerate(zip(*map(direction,pair))):
        c = -(1+p*n)/(p+n)
        sine = iv.sqrt(1-c*c)
        cot_beta = (1-p*n)/((p+n)*sine)
        radii.append(max(depths[i].b,depths[i-1].b)*iv.sqrt(1+cot_beta**2))
        turns.append((-c,sine))
    radius = max(r.b for r in radii)
    # Unit inradius, first edge horizontal; outward normals rotate by pi-alpha.
    normals = [(interval(0),interval(-1))]
    for c,s in turns[1:]:
        x,y = normals[-1]
        normals.append((c*x-s*y,s*x+c*y))
    for i,(x,y) in enumerate(normals):
        u,v = normals[i-1]
        det = u*y-v*x
        corners.append(((y-v)/det,(u-x)/det))
    carriers = [(i,) for i in range(4)]+[(i,(i+1)%4) for i in range(4)]
    for i,j in carriers[4:]:
        if not sum((a-b)**2 for a,b in zip(corners[i],corners[j])) > (2*radius)**2:
            raise ValueError("Strip endpoints might reverse their flat order.")
    for i,first in enumerate(carriers):
        for second in carriers[i+1:]:
            if set(first).intersection(second):
                continue
            for axis in (0,1):
                a = [corners[k][axis] for k in first]
                b = [corners[k][axis] for k in second]
                separation = max(min(z.a for z in a)-max(z.b for z in b),
                                 min(z.a for z in b)-max(z.b for z in a))
                if separation > 2*radius:
                    break
            else:
                raise ValueError("Disjoint carriers lack a clearance certificate.")
    return float(radius.b)


def strict_sign(v):
    if v > 0:
        return 1
    if v < 0:
        return -1
    raise ValueError("Precision was insufficient to establish a strict sign.")


def extrema_candidates(group, lo, hi):
    """Rule out a term if another wins at both ends of the interval."""
    candidates = []
    for i,(n,b) in enumerate(group):
        for j,(m,c) in enumerate(group):
            if i == j:
                continue
            const, slope = m-n, m*b-n*c
            right = slope if hi is None else const+slope*hi
            if const+slope*lo > 0 and right > 0:
                break
        else:
            candidates.append((n,b))
    return candidates


def poly_product(factors):
    coeffs = [interval(1)]
    for a,b in factors:
        nxt = [interval(0) for _ in range(len(coeffs)+1)]
        for i,c in enumerate(coeffs):
            nxt[i] += a*c
            nxt[i+1] += b*c
        coeffs = nxt
    return coeffs


def root_budget(terms, lo, hi):
    # Map this cell to y>0. The positive common factors do not affect signs.
    factors = [(1+b*lo, b if hi is None else 1+b*hi) for _,b in terms]
    coeffs = [interval(0) for _ in factors]
    for i,(n,_) in enumerate(terms):
        for j,c in enumerate(poly_product(factors[:i]+factors[i+1:])):
            coeffs[j] += (n if i < 2 else -n)*c
    # An interval containing zero can have either sign. Maximize variations
    # over both possibilities; omitting an exact zero cannot add variations.
    choices = [(1,) if c > 0 else (-1,) if c < 0 else (-1,1) for c in coeffs]
    return max(sum(a!=b for a,b in zip(seq,seq[1:])) for seq in product(*choices))


def groups(design,t):
    out = []
    for gains in gain_pair(design,t):
        for side in (1,-1):
            out.append([(interval(d)*abs(g),g**2) for d,g in zip(design.depths,gains) if side*g > 0])
    return out


def gap_sign(terms, x):
    ranges = []
    for group in terms:
        values = [n/b if x is None else n/(1+b*interval(x)) for n,b in group]
        ranges.append(iv.mpf([max(v.a for v in values),max(v.b for v in values)]))
    return strict_sign(ranges[0]+ranges[1]-ranges[2]-ranges[3])


def certify_cell(terms, left, right, depth=0):
    lo = interval(left)
    hi = None if right is None else interval(right)
    options = [extrema_candidates(group,lo,hi) for group in terms]
    budget = sum(root_budget(choice,lo,hi) for choice in product(*options))
    changes = gap_sign(terms,left) != gap_sign(terms,right)
    if budget <= int(changes):
        if budget != int(changes):
            raise ValueError("A sign change exceeded its polynomial root budget.")
        return [(left,right)] if changes else []
    if depth > 40:
        raise ValueError("Could not isolate all roots on a cell.")
    mid = max(1,2*left) if right is None else (left+right)/2
    return certify_cell(terms,left,mid,depth+1)+certify_cell(terms,mid,right,depth+1)


def certificate(count):
    design = DESIGNS[count]
    left_t,right_t = design.cd_bounds
    iv.dps = 55
    box = iv.mpf([left_t,right_t])
    angle_sum_sine(design,box)
    end_signs = [strict_sign(angle_sum_sine(design,iv.mpf(t))) for t in (left_t,right_t)]
    if end_signs != [-1,1]:
        raise ValueError("The angle sum was not bracketed.")
    terms = groups(design,box)
    probes = [Rational(v)**2 for v in design.probes]
    signs = [gap_sign(terms,x) for x in probes]
    if signs != [(-1)**i for i in range(count+1)]:
        raise ValueError("Height signs did not alternate.")
    cuts = [Rational(0),*probes,None]
    roots = [root for l,r in zip(cuts,cuts[1:]) for root in certify_cell(terms,l,r)]
    if len(roots) != count:
        raise ValueError(f"Expected exactly {count} isolated roots.")
    brackets = []
    for left,right in roots:
        sign = gap_sign(terms,left)
        for _ in range(60):
            if degrees(2*atan(sqrt(float(right)))-2*atan(sqrt(float(left)))) < 0.001:
                break
            mid = (left+right)/2
            try:
                middle_sign = gap_sign(terms,mid)
            except ValueError:
                break
            if middle_sign == sign:
                left = mid
            else:
                right = mid
        brackets.append(dict(x_lower=str(left),x_upper=str(right),
                             angle_bounds_deg=[degrees(2*atan(sqrt(float(x)))) for x in (left,right)]))
    return dict(clearance_radius_upper_rounded_up=ceil(1000*verify_panel_clearance(design,box))/1000,
                CD_gain_interval=list(design.cd_bounds), angle_sum_sine_signs=end_signs,
                q_probes=list(design.probes), gap_signs=signs, isolated_reversals=len(roots),
                root_brackets=brackets)


def write_results(folder):
    result = {count: certificate(count) for count in DESIGNS}
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "convex_reversals.json").write_text(json.dumps(result,indent=2)+"\n")
    for count, report in result.items():
        print(f"Certified {count} reversals in {len(report['root_brackets'])} disjoint intervals.")


if __name__ == "__main__":
    write_results(Path("results"))
