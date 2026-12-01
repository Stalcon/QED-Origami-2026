"""Verify height-order bounds for constant-ratio branches over the full positive input range."""

from collections import Counter
from itertools import combinations, permutations

from sympy import Rational, sign

from .height_crossings import crossings


def envelope_chains(ranks):
    """Use every strip once, in decreasing slope order within each sign group."""
    chains = set()
    # Exchanging the names of the upper and lower groups gives the same states.
    for size in range(1, 4):
        for group in combinations(ranks, size):
            if ranks[0] not in group:
                continue
            other = tuple(slope for slope in ranks if slope not in group)
            advances = [0] * (len(group) - 1) + [1] * (len(other) - 1)
            for moves in set(permutations(advances)):
                i = j = 0
                states = [(group[i], other[j])]
                for move in moves:
                    if move == 0:
                        i += 1
                    else:
                        j += 1
                    states.append((group[i], other[j]))
                chains.add(tuple(states))
    return chains


def cell_budget(first, second):
    # A shared active input term cancels exactly. Remaining signs identify the branch.
    signed = [(r, 1) for r in first if r not in second]
    signed.extend((r, -1) for r in second if r not in first)
    signs = [s for _, s in sorted(signed)]
    changes = sum(a != b for a, b in zip(signs, signs[1:]))
    return changes, signs[0], signs[-1]


def five_cell_budgets():
    histogram = Counter()
    paths = set(permutations((0, 0, 1, 1)))
    for shared in range(7):
        exclusive = [i for i in range(7) if i != shared]
        for first in combinations(exclusive, 3):
            first_chains = envelope_chains(sorted((*first, shared)))
            second_chains = envelope_chains(sorted(set(range(7)) - set(first)))
            for a in first_chains:
                for b in second_chains:
                    budgets = [[cell_budget(u, v) for v in b] for u in a]
                    for path in paths:
                        i = j = score = 0
                        previous = None
                        for step in (*path, None):
                            changes, near, far = budgets[i][j]
                            score += changes
                            if previous is not None and previous != near:
                                score -= 1
                            previous = far
                            if step == 0:
                                i += 1
                            elif step == 1:
                                j += 1
                        histogram[score] += 1
    return histogram


def rectangle_terms(h, depths, plus):
    gains = [Rational(1)]
    for corner in range(1, 4):
        multiplier = -h[corner] if corner in plus else 1 / h[corner]
        gains.append(gains[-1] / multiplier)
    return [(0, 0)] + [(2*d*a, a*a) for d, a in zip(depths, gains)]


def extrema_at_ends(terms):
    def extreme_indices(values):
        return values.index(max(values)), values.index(min(values))
    return (extreme_indices([n for n, _ in terms]),
            extreme_indices([n/b if b else 0 for n, b in terms]))


def pair_family(first, second):
    """Classify a full-interval pair with the four-strip, common-input geometry."""
    slopes = [[b for n, b in branch if n] for branch in (first, second)]
    if min(slopes[0]) >= max(slopes[1]) or min(slopes[1]) >= max(slopes[0]):
        return "separated gains", 1

    for branch in (first, second):
        start = [n for n, _ in branch]
        end = [n/b if b else 0 for n, b in branch]
        if not all(any(a == extreme(start) and b == extreme(end) for a, b in zip(start, end))
                   for extreme in (min, max)):
            break
    else:
        return "fixed extrema", 3

    mixed = sum(any(n > 0 for n, _ in branch) and any(n < 0 for n, _ in branch)
                for branch in (first, second))
    return "moving extrema", (7, 12, 13)[mixed]


def verify_witnesses():
    h = list(map(Rational, (4, 11, 13, "52/11")))
    depths = [Rational(w, 4000) for w in (2, 27, 373, 42)]
    branches = [rectangle_terms(h, depths, plus) for plus in ((0, 2), (1, 3))]
    for terms in branches:
        start, end = extrema_at_ends(terms)
        assert start == end
    gap_signs = []
    for x in map(Rational, (0, "1/10", 2, 100)):
        spans = []
        for terms in branches:
            heights = [n / (1 + b*x) for n, b in terms]
            spans.append(max(heights) - min(heights))
        gap_signs.append(sign(spans[0] - spans[1]))
    assert gap_signs == [1, -1, 1, -1]
    roots, _, plateaus = crossings(branches)
    assert not plateaus and sum(root[2] for root in roots) == 3

    branches = [rectangle_terms([Rational(3)]*4, [1]*4, plus) for plus in ((0, 3), (1, 2))]
    assert all(b >= 1 for _, b in branches[0][1:])
    assert all(b <= 1 for _, b in branches[1][1:])
    roots, _, plateaus = crossings(branches)
    assert not plateaus and len(roots) == 1 and roots[0][:3] == (1, 1, True)


if __name__ == "__main__":
    verify_witnesses()
    budgets = five_cell_budgets()
    assert max(budgets) == 13
    print("Sharp witnesses verified for one and three reversals.")
    print(f"{sum(budgets.values())} five-cell orderings checked; largest root budget {max(budgets)}.")
