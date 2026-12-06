"""The Merge Markov chain K of Marcolli-Xiao (arXiv:2611.20305, eq. 2.2-2.5) on binary forests with n labelled
leaves, built from Xiao's coproduct (arXiv:2603.20598, Def. 2.1 and Prop. 2.1: one term per subset of leaves), and
lumped exactly onto unlabelled forest shapes (the chain commutes with relabelling, so every orbit of the symmetric
group is a block of a row-lumpable partition).

Definitions are in PROBLEM.md. Trees: a leaf is an int; an internal vertex is a frozenset of its two children.
"""
from __future__ import annotations

import itertools
import math
from collections import defaultdict
from functools import lru_cache

MOVE_TYPES = ("ID", "vM", "EM", "SM")


# ----------------------------------------------------------------------------------------------- trees and forests
def leaves(T):
    if isinstance(T, int):
        return frozenset((T,))
    a, b = tuple(T)
    return leaves(a) | leaves(b)


def M(a, b):
    """Merge: the tree whose root has children a and b."""
    return frozenset((a, b))


def restrict(T, keep):
    """T restricted to the leaves in `keep` (unary vertices suppressed); None if nothing is kept."""
    if isinstance(T, int):
        return T if T in keep else None
    a, b = tuple(T)
    ra, rb = restrict(a, keep), restrict(b, keep)
    if ra is None:
        return rb
    if rb is None:
        return ra
    return frozenset((ra, rb))


def n_leaves(T):
    return 1 if isinstance(T, int) else sum(n_leaves(c) for c in T)


@lru_cache(maxsize=None)
def canon(T):
    """Canonical string of the unlabelled shape of T."""
    if isinstance(T, int):
        return "x"
    a, b = sorted(canon(c) for c in T)
    return "(" + a + b + ")"


def forest_shape(F):
    return tuple(sorted(canon(T) for T in F))


def shape_partition(shape):
    return tuple(sorted((s.count("x") for s in shape), reverse=True))


def is_comb(T):
    """Every internal vertex has at least one leaf child."""
    if isinstance(T, int):
        return True
    a, b = tuple(T)
    if isinstance(a, int) or isinstance(b, int):
        return is_comb(a) and is_comb(b)
    return False


def comb_shape(n):
    s = "x"
    for _ in range(n - 1):
        s = "(" + "".join(sorted(("x", s))) + ")"
    return s


# ----------------------------------------------------------------------------------------------- the moves of K
def _vertices(T, root=True, parent=None):
    """List of (subtree, parent_subtree_or_None, is_root) for every vertex of T (root first)."""
    out = [(T, parent, root)]
    if not isinstance(T, int):
        for c in T:
            out += _vertices(c, False, T)
    return out


def moves_K(F):
    """All terms of K(F) with |F_S| in {1, 2}, as a list of (target_forest, move_type).

    A term with one component in the left channel is S = L(u) for a vertex u (identity if u is a component root,
    virtual Merge otherwise). A term with two components is S = L(u) ∪ L(w) for vertices u, w that are disjoint and
    not siblings (siblings would give the single component above them); EM if both are component roots, SM otherwise.
    """
    comps = list(F)
    verts = []  # (component index, subtree, parent, is_root, leafset)
    for i, T in enumerate(comps):
        for (u, par, is_root) in _vertices(T):
            verts.append((i, u, par, is_root, leaves(u)))
    out = []

    def rest_after(removed_by_comp):
        res = []
        for i, T in enumerate(comps):
            rem = removed_by_comp.get(i)
            if rem is None:
                res.append(T)
            else:
                r = restrict(T, leaves(T) - rem)
                if r is not None:
                    res.append(r)
        return res

    # one-component terms
    for (i, u, par, is_root, L) in verts:
        tgt = frozenset(rest_after({i: L}) + [u])
        out.append((tgt, "ID" if is_root else "vM"))
    # two-component terms
    for x, y in itertools.combinations(range(len(verts)), 2):
        i, u, pu, ru, Lu = verts[x]
        j, w, pw, rw, Lw = verts[y]
        if i == j:
            if Lu & Lw:
                continue  # comparable (one contains the other)
            if pu is not None and pu is pw:
                continue  # siblings
            removed = {i: Lu | Lw}
        else:
            removed = {i: Lu, j: Lw}
        tgt = frozenset(rest_after(removed) + [M(u, w)])
        out.append((tgt, "EM" if (ru and rw) else "SM"))
    return out


def moves_K_bruteforce(F):
    """Reference implementation: enumerate all subsets S of the leaves (Xiao, Prop. 2.1). Slow; for tests."""
    comps = list(F)

    def maxsub(T, S):
        if leaves(T) <= S:
            return [T]
        if isinstance(T, int):
            return []
        a, b = tuple(T)
        return maxsub(a, S) + maxsub(b, S)

    allL = sorted(set().union(*[leaves(T) for T in comps]))
    out = []
    for k in range(len(allL) + 1):
        for S in itertools.combinations(allL, k):
            S = frozenset(S)
            left = []
            right = []
            for T in comps:
                part = S & leaves(T)
                left += [(A, A is T or A == T) for A in (maxsub(T, part) if part else [])]
                r = restrict(T, leaves(T) - part)
                if r is not None:
                    right.append(r)
            if len(left) == 1:
                (A, whole), = left
                out.append((frozenset(right + [A]), "ID" if whole else "vM"))
            elif len(left) == 2:
                (A, wa), (B, wb) = left
                out.append((frozenset(right + [M(A, B)]), "EM" if (wa and wb) else "SM"))
    return out


# ----------------------------------------------------------------------------------------------- unlabelled shapes
@lru_cache(maxsize=None)
def tree_shapes(k):
    """Canonical strings of all unlabelled binary tree shapes with k leaves."""
    if k == 1:
        return ("x",)
    out = set()
    for a in range(1, k // 2 + 1):
        b = k - a
        for sa in tree_shapes(a):
            for sb in tree_shapes(b):
                if a == b and sa > sb:
                    continue
                out.add("(" + "".join(sorted((sa, sb))) + ")")
    return tuple(sorted(out))


def forest_shapes(n):
    """All unlabelled forest shapes with n leaves, as sorted tuples of tree canonical strings."""
    out = []

    def rec(remaining, max_key, acc):
        if remaining == 0:
            out.append(tuple(sorted(acc)))
            return
        for k in range(remaining, 0, -1):
            for s in tree_shapes(k):
                key = (k, s)
                if max_key is not None and key > max_key:
                    continue
                rec(remaining - k, key, acc + [s])

    rec(n, None, [])
    return sorted(set(out))


def _parse(s, it):
    """Build a labelled tree from a canonical string, taking labels from iterator `it`."""
    if s == "x":
        return next(it)
    # split "(AB)" into A and B at depth 0
    inner = s[1:-1]
    depth = 0
    for idx, ch in enumerate(inner):
        if ch == "(":
            depth += 1
        elif ch == ")":
            depth -= 1
        if depth == 0:
            cut = idx + 1
            break
    return frozenset((_parse(inner[:cut], it), _parse(inner[cut:], it)))


def representative(shape):
    it = iter(range(sum(s.count("x") for s in shape)))
    return frozenset(_parse(s, it) for s in shape)


@lru_cache(maxsize=None)
def tree_aut(s):
    if s == "x":
        return 1
    inner = s[1:-1]
    depth = 0
    for idx, ch in enumerate(inner):
        depth += (ch == "(") - (ch == ")")
        if depth == 0:
            cut = idx + 1
            break
    a, b = inner[:cut], inner[cut:]
    return tree_aut(a) * tree_aut(b) * (2 if a == b else 1)


def orbit_size(shape):
    """Number of labelled forests with this unlabelled shape: n! / |Aut|."""
    n = sum(s.count("x") for s in shape)
    aut = 1
    for s, m in _counts(shape).items():
        aut *= tree_aut(s) ** m * math.factorial(m)
    return math.factorial(n) // aut


def _counts(seq):
    d = defaultdict(int)
    for x in seq:
        d[x] += 1
    return d


# ----------------------------------------------------------------------------------------------- lumped chain
def lumped_counts(n, progress=False):
    """For every forest shape s: counts[type][s'] = number of terms of K from one labelled forest of shape s whose
    target has shape s'. Returns (shapes, index, counts) with counts[i] = {type: {j: count}}."""
    shapes = forest_shapes(n)
    index = {s: i for i, s in enumerate(shapes)}
    counts = []
    for i, s in enumerate(shapes):
        F = representative(s)
        c = {t: defaultdict(int) for t in MOVE_TYPES}
        for tgt, typ in moves_K(F):
            c[typ][index[forest_shape(tgt)]] += 1
        counts.append({t: dict(v) for t, v in c.items()})
        if progress and i % 500 == 0:
            print(f"  n={n}: {i}/{len(shapes)} shapes", flush=True)
    return shapes, index, counts


def shannon(partition):
    n = sum(partition)
    return -sum((k / n) * math.log(k / n) for k in partition)


def cost(shape, move_type, family, target=None):
    """Cost of a term of K from a forest of this shape. The coproduct cost also needs the target's shape."""
    b0 = len(shape)
    if family == "entropy":
        return shannon(shape_partition(shape))
    if family == "coproduct":
        # trees in the two parts F_S and R_S of the coproduct term, minus one: the target has |R_S| + 1
        # components, and |F_S| is 2 for EM and SM, 1 for ID and vM
        return (len(target) - 1) + (1 if move_type in ("EM", "SM") else 0)
    if family == "component_sm":
        return (b0 - 1) + (1 if move_type == "SM" else 0)
    if family == "component":
        return b0 - 1
    if family == "none":
        return 0.0
    raise ValueError(family)


def weighted_matrix(shapes, counts, family, t, drop_identity=False):
    import numpy as np

    N = len(shapes)
    W = np.zeros((N, N))
    for i, s in enumerate(shapes):
        for typ in MOVE_TYPES:
            if drop_identity and typ == "ID":
                continue
            for j, m in counts[i][typ].items():
                W[i, j] += m * t ** cost(s, typ, family, shapes[j])
    return W


def perron(W, polish=3):
    """PF eigenvalue, right eigenvector eta and left eigenvector Psi of a nonnegative irreducible matrix, with a few
    steps of shifted inverse iteration to make small components accurate."""
    import numpy as np
    import scipy.linalg as sl

    w, vl, vr = sl.eig(W, left=True, right=True)
    k = int(np.argmax(w.real))
    lam = float(w[k].real)
    eta = np.abs(vr[:, k].real)
    psi = np.abs(vl[:, k].real)
    if polish:
        N = W.shape[0]
        sigma = lam * (1 + 1e-11) + 1e-300
        lu = sl.lu_factor(sigma * np.eye(N) - W)
        for _ in range(polish):
            eta = sl.lu_solve(lu, eta)
            eta /= eta.sum()
            psi = sl.lu_solve(lu, psi, trans=1)
            psi /= psi.sum()
        lam = float((W @ eta).sum() / eta.sum())
    return lam, eta / eta.sum(), psi / psi.sum()


def stationary_by_shape(W):
    """Stationary mass of each shape (orbit) of the lumped chain: eta(s) * Psi(s), normalised."""
    lam, eta, psi = perron(W)
    pi = eta * psi
    return lam, pi / pi.sum()
