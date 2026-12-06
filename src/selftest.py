"""Internal consistency tests for src/chain.py (the independent checker is verify.py).

1. moves_K (vertex/pair enumeration) equals moves_K_bruteforce (all subsets of leaves) on every labelled forest with
   n <= 6 leaves, as multisets of (target, move type).
2. Shape enumeration: orbit sizes add up to |X_n|; tree orbit sizes add up to (2n-3)!!; the comb orbit has n!/2 trees.
3. Lumping: for every labelled forest with n <= 6, the shape counts of its terms equal those of its shape's
   representative (row-lumpability).
"""
import itertools
import math
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from chain import (moves_K, moves_K_bruteforce, forest_shapes, orbit_size, forest_shape, representative,
                   comb_shape, tree_shapes)


def all_trees(labels):
    labels = tuple(sorted(labels))
    if len(labels) == 1:
        return [labels[0]]
    first, rest = labels[0], labels[1:]
    res = []
    for k in range(len(rest)):
        for comb in itertools.combinations(rest, k):
            A = (first,) + comb
            B = tuple(x for x in rest if x not in comb)
            for ta in all_trees(A):
                for tb in all_trees(B):
                    res.append(frozenset((ta, tb)))
    return res


def set_partitions(items):
    items = list(items)
    if not items:
        yield []
        return
    first, rest = items[0], items[1:]
    for p in set_partitions(rest):
        yield [[first]] + p
        for i in range(len(p)):
            yield p[:i] + [[first] + p[i]] + p[i + 1:]


def all_forests(n):
    out = []
    for p in set_partitions(range(n)):
        for combo in itertools.product(*[all_trees(b) for b in p]):
            out.append(frozenset(combo))
    return out


def dfact(m):
    return math.prod(range(m, 0, -2)) if m > 0 else 1


def main(nmax=6):
    ok = True
    for n in range(2, nmax + 1):
        forests = all_forests(n)
        shapes = forest_shapes(n)
        sizes = {s: orbit_size(s) for s in shapes}
        c1 = sum(sizes.values()) == len(forests)
        trees = [s for s in shapes if len(s) == 1]
        c2 = sum(sizes[s] for s in trees) == dfact(2 * n - 3)
        c3 = sizes[(comb_shape(n),)] == (math.factorial(n) // 2 if n >= 2 else 1)
        c4 = len(trees) == len(tree_shapes(n))
        bad_moves = 0
        bad_lump = 0
        rep_counts = {}
        for s in shapes:
            rep_counts[s] = Counter((forest_shape(t), typ) for t, typ in moves_K(representative(s)))
        for F in forests:
            a = Counter(moves_K(F))
            b = Counter(moves_K_bruteforce(F))
            if a != b:
                bad_moves += 1
            c = Counter((forest_shape(t), typ) for t, typ in moves_K(F))
            if c != rep_counts[forest_shape(F)]:
                bad_lump += 1
        line = (f"n={n}: forests={len(forests)} shapes={len(shapes)} orbit-sum={c1} tree-sum={c2} "
                f"comb-count={c3} tree-shapes={c4} move-mismatches={bad_moves} lumping-mismatches={bad_lump}")
        print(line)
        ok &= c1 and c2 and c3 and c4 and bad_moves == 0 and bad_lump == 0
    print("SELFTEST", "PASS" if ok else "FAIL")
    return ok


if __name__ == "__main__":
    sys.exit(0 if main(int(sys.argv[1]) if len(sys.argv) > 1 else 6) else 1)
