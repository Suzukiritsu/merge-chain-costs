"""The 2025 chain of Marcolli-Skigin (arXiv:2512.18861 v1), used only to validate the reading of their conventions in PROBLEM.md:
External Merge, Internal Merge and minimal Sideward Merge on labelled binary forests, the all-singletons workspace
excluded, one edge per distinct target (their section 9.3). See PROBLEM.md, section 5.
"""
import itertools
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from chain import leaves, restrict, M, _vertices, shape_partition, forest_shape
from selftest import all_forests


def moves_ms25(F):
    comps = list(F)
    out = []
    for A, B in itertools.combinations(comps, 2):  # EM
        out.append((frozenset([T for T in comps if T is not A and T is not B] + [M(A, B)]), "EM"))
    for T in comps:  # IM: non-root vertex v that is not a child of the root
        if isinstance(T, int) or len(leaves(T)) < 3:
            continue
        for (v, par, is_root) in _vertices(T):
            if is_root or par is T:
                continue
            q = restrict(T, leaves(T) - leaves(v))
            out.append((frozenset([X for X in comps if X is not T] + [M(v, q)]), "IM"))
    comp_of = {x: T for T in comps for x in leaves(T)}
    for x, y in itertools.combinations(sorted(comp_of), 2):  # minimal SM
        Tx, Ty = comp_of[x], comp_of[y]
        if isinstance(Tx, int) and isinstance(Ty, int):
            continue  # two single-leaf components: that is EM
        if Tx is Ty and len(leaves(Tx)) == 2:
            continue  # the two leaves of a cherry component: identity
        rest = []
        for T in comps:
            if T is Tx or T is Ty:
                r = restrict(T, leaves(T) - {x, y})
                if r is not None:
                    rest.append(r)
            else:
                rest.append(T)
        out.append((frozenset(rest + [M(x, y)]), "SM"))
    return out


def reduced_matrix(n, distinct_targets=True):
    forests = [F for F in all_forests(n) if len(F) < n]
    fib = defaultdict(list)
    for F in forests:
        fib[shape_partition(forest_shape(F))].append(F)
    order = sorted(fib, key=lambda p: (len(p), p), reverse=True)
    index = {F: i for i, F in enumerate(forests)}
    A = np.zeros((len(forests), len(forests)))
    for F in forests:
        targets = [t for t, _ in moves_ms25(F)]
        if distinct_targets:
            targets = set(targets)
        for t in targets:
            A[index[F], index[t]] += 1
    part_of = [shape_partition(forest_shape(F)) for F in forests]
    R = np.zeros((len(order), len(order)))
    rows_constant = True
    for a, p in enumerate(order):
        rows = []
        for F in fib[p]:
            rows.append([sum(A[index[F], index[G]] for G in fib[q]) for q in order])
        rows_constant &= all(r == rows[0] for r in rows)
        R[a] = rows[0]
    return order, R, rows_constant, {p: len(fib[p]) for p in order}, A, forests


if __name__ == "__main__":
    order, R, ok, sizes, A, forests = reduced_matrix(4)
    print("partitions:", order, "rows constant on fibres:", ok)
    print(R)
