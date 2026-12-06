#!/usr/bin/env python3
"""verify.py -- independent checker for results/ (formats: PROBLEM.md section 7).

Written from PROBLEM.md alone (definitions in sections 1-5); it shares no code with src/.
Run from this folder (about 1 minute on an idle M2, 2 BLAS threads, about 200 MB):

    .venv/bin/python -I verify.py             # default run
    .venv/bin/python -I verify.py --help      # options: --seed, --sample, --table-nmax, ...

Each check prints one PASS / FAIL / SKIP line; the run ends with a verdict, and the exit
code is 0 only if no check fails (SKIP does not fail).

How K is built: a labelled workspace is stored as the leaf sets (bitmasks) of its vertices
with two or more leaves; for nonplanar binary trees with distinct labels this laminar family
determines the forest. The term of S in [n] has left channel F_S (maximal subtrees whose leaf
sets lie in S) and right channel R_S (each component not inside S restricted to its leaves
outside S; the leaf sets of T|U are the nonempty sets C & U); it is kept when |F_S| = 1 (ID
if F_S is a whole component, else vM) or |F_S| = 2 (EM if both are whole components, else
SM). This construction is cross-checked against a literal one (nested trees, deletion and
suppression of vertices) on every workspace and every S for n <= 7 and on sampled shapes
for n = 8..14, and the subsets S against the binary-admissible cuts of [Xia26] Def. 2.1.
The coproduct cost of a term (section 4) is counted from its two channels, c = |F_S| +
|R_S| - 1 (|R_S| = the components not inside S); the literal construction counts the same
two lists. On every term (all labelled workspaces for n <= 7, the representatives for
n = 8..14) c must equal (b0(y) - 1) + [EM or SM], y the result, and b - 1 (ID, EM), b (vM),
b or b + 1 (SM) from b components, as section 4 states; the first form depends only on the
move type and the target shape, and is the one used on lumped matrices.

 [1] lumped/nNN.json: shape lists, orbit sizes n!/|Aut|, their sums |X_n| and (2n-3)!!;
     K on ALL labelled workspaces for n <= 7 (exact counts + row-lumpability); every shape
     for n = 8..12 and a seeded sample for n = 13, 14, from random labelled representatives
     with all 2^n subsets S (two labellings each). The coproduct-cost identities above.
 [2] section 5: the 2025 chain at n = 4 from its description; (9.14) with distinct targets;
     PF eigenvalue (exact rational bracket); (9.15); the operation-count variant; the n = 4
     terms of K into {3,1} from the balanced tree and the comb; validation.json.
 [3] effective.json: every field; labelled trees for n <= 7, own shape lumping for n >= 8.
 [4] table.tsv: n <= 6 on the labelled matrix A_t (PF pair found on the orbit quotient and
     verified on the labelled matrix by componentwise Collatz-Wielandt brackets; for n <= 5
     also solved directly on the labelled matrix); 7 <= n <= 12 (--table-nmax) with own
     lumped matrices. The solver (pf_log) works in the log domain, because at t = 1e-6
     eigenvector entries reach 1e-396, below the double range. A Collatz-Wielandt bracket
     certifies lambda; the stationary law is pinned down by iterating until the vectors stop
     changing, since with identity terms and small t the eigenvalues near lambda cluster.
     Exact rational Collatz-Wielandt brackets for the component-cost rows with n <= 6.
     The coproduct rows (section 4: weight t^(|F_S| + |R_S| - 1) per term) get the same
     treatment and check lines of their own (exact brackets for n <= 6 too). For K under
     this cost the tree block of A_t is the identity and lambda = 1 + O(t^2), so at small t
     the eigenvalues cluster within about (2n - 2) t^2 (1e-11 at t = 1e-6). Each K row with
     t <= 1e-2 is therefore also solved by reduction to the trees (pf_tree_reduced, which
     carries the O(t^2) dynamics directly), and for n <= 8 and t <= 1e-4 by a 60-digit
     Decimal Noda iteration (pf_decimal: no floating point); both must agree with the main
     route to 1e-9 (lambda relative, masses absolute).
 [5] claim (C): no term of K-circle from a tree to a tree (all labelled trees, n <= 8), and
     the recomputed K0 tree masses are <= 1/2 (all costs, the coproduct cost included).
 [6] corollary_a.json (K; costs component_sm and coproduct; t = 1e-2, 1e-3, 1e-4; n = 3..10):
     exactly these 48 records, then every field but relative_residual (a diagnostic, not
     checked). The rescaled chain P_t(x, y) = A_t(x, y) eta(y) / (lambda eta(x)) is rebuilt
     from the PF pair of my own lumped matrix (pf_log). P_t(x, m) is the part of row x
     carried by the terms of type m: each term x -> y of weight w gives w eta(y) / (lambda
     eta(x)), so a target reached by two terms (the vM terms of the two root children) is
     not counted twice. Every row of P_t must sum to 1 within 1e-9 before anything is
     compared. lambda: rel 1e-6; the probabilities and the vM ratio (P_t(x, vM) divided by
     (2n - 2) t for component_sm and by (2n - 2) t^2 for coproduct): abs 1e-6. A second
     solver must give the same fields to 1e-9: pf_dense for component_sm, pf_tree_reduced
     for coproduct (pf_dense resolves the eigenvalue cluster of the coproduct cost at
     t = 1e-4 only to about 1e-7). For n <= 6 the fields are taken over every labelled
     workspace from its own terms (eta lifted from the quotient, rows of P_t checked on the
     labelled matrix, coproduct weights from each term's own channels), and for n <= 5
     also from a direct solve on the labelled matrix.
"""
import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
           "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "2"

import argparse
import gc
import itertools
import json
import math
import random
import sys
import time
import warnings
from array import array
from collections import Counter, defaultdict
from fractions import Fraction
from functools import lru_cache

import numpy as np
import scipy.linalg as sla
import scipy.sparse as sp
from scipy.sparse.csgraph import connected_components

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "results")
NMAX = 14
LOG_NMAX = 12        # largest n of table.tsv recomputable here: dense LU on 1454 shapes (17 MB)
TYP = ("ID", "vM", "EM", "SM")
TCODE = {s: i for i, s in enumerate(TYP)}

# ----------------------------------------------------------------------------------------
# reporting

STATUS = []


def report(status, label, detail=""):
    STATUS.append((status, label))
    line = f"{status:<4}  {label}"
    if detail:
        line += f"  [{detail}]"
    print(line, flush=True)


def check(ok, label, detail=""):
    report("PASS" if ok else "FAIL", label, detail)
    return ok


def head(title):
    print(f"\n== {title} ==", flush=True)


# ----------------------------------------------------------------------------------------
# bit utilities and counting

POP = [0] * (1 << NMAX)
for _i in range(1, 1 << NMAX):
    POP[_i] = POP[_i >> 1] + (_i & 1)
SALL = {n: np.arange(1 << n, dtype=np.int64) for n in range(1, NMAX + 1)}
PCN = {n: np.array(POP[: 1 << n], dtype=np.int64) for n in range(1, NMAX + 1)}


def bit_list(m):
    out = []
    while m:
        low = m & -m
        out.append(low.bit_length() - 1)
        m ^= low
    return out


def dfact(m):
    r = 1
    while m > 1:
        r *= m
        m -= 2
    return r


def n_trees(k):
    """Number of labelled trees on k leaves, (2k-3)!! ((-1)!! = 1)."""
    return dfact(2 * k - 3)


@lru_cache(None)
def n_workspaces(m):
    """|X_m| = sum over set partitions of prod (2|B|-3)!!, by the block of one element."""
    if m == 0:
        return 1
    return sum(math.comb(m - 1, k - 1) * n_trees(k) * n_workspaces(m - k)
               for k in range(1, m + 1))


# ----------------------------------------------------------------------------------------
# unlabelled shapes (canonical strings of PROBLEM.md section 7)

def join(a, b):
    return "(" + a + b + ")" if a <= b else "(" + b + a + ")"


@lru_cache(None)
def split_children(s):
    inner = s[1:-1]
    depth = 0
    for i, ch in enumerate(inner):
        if ch == "(":
            depth += 1
        elif ch == ")":
            depth -= 1
        if depth == 0:
            return inner[: i + 1], inner[i + 1:]
    raise ValueError(s)


@lru_cache(None)
def tree_shapes(k):
    if k == 1:
        return ("x",)
    out = set()
    for i in range(1, k // 2 + 1):
        for a in tree_shapes(i):
            for b in tree_shapes(k - i):
                out.add(join(a, b))
    return tuple(sorted(out))


def int_partitions(n, maxp=None):
    if maxp is None:
        maxp = n
    if n == 0:
        yield ()
        return
    for k in range(min(n, maxp), 0, -1):
        for rest in int_partitions(n - k, k):
            yield (k,) + rest


def forest_shapes(n):
    out = []
    for p in int_partitions(n):
        groups = sorted(Counter(p).items())
        choices = [list(itertools.combinations_with_replacement(tree_shapes(k), mult))
                   for k, mult in groups]
        for combo in itertools.product(*choices):
            out.append(tuple(sorted(s for c in combo for s in c)))
    return out


@lru_cache(None)
def aut_tree(s):
    if s == "x":
        return 1
    a, b = split_children(s)
    return aut_tree(a) * aut_tree(b) * (2 if a == b else 1)


def orbit_size(n, shape):
    """Labelled workspaces of a forest shape: n!/|Aut|."""
    a = 1
    for s, mult in Counter(shape).items():
        a *= aut_tree(s) ** mult * math.factorial(mult)
    f = math.factorial(n)
    assert f % a == 0
    return f // a


def comb_string(n):
    s = "x"
    for _ in range(n - 1):
        s = "(" + "".join(sorted(["x", s])) + ")"
    return s


@lru_cache(None)
def is_comb_shape(s):
    """Section 1: every internal vertex has at least one leaf among its two children."""
    if s == "x":
        return True
    a, b = split_children(s)
    return (a == "x" or b == "x") and is_comb_shape(a) and is_comb_shape(b)


def shape_partition(shape):
    return tuple(sorted((s.count("x") for s in shape), reverse=True))


# ----------------------------------------------------------------------------------------
# labelled workspaces as laminar families of leaf sets (bitmasks)

@lru_cache(None)
def trees_on(mask):
    """All labelled trees on the leaves in mask, each as a tuple of its non-singleton
    leaf sets; the root split {A, B} is listed once (A holds the lowest leaf)."""
    if mask & (mask - 1) == 0:
        return ((),)
    low = mask & -mask
    rest = mask ^ low
    out = []
    a = rest
    while True:
        b = rest ^ a
        if b:
            for ta in trees_on(low | a):
                for tb in trees_on(b):
                    out.append(ta + tb + (mask,))
        if a == 0:
            break
        a = (a - 1) & rest
    return tuple(out)


def workspaces(n):
    """All of X_n (set partitions of [n] times trees on the blocks), as sorted keys."""
    out = []

    def rec(rem, acc):
        if rem == 0:
            out.append(tuple(sorted(acc)))
            return
        low = rem & -rem
        rest = rem ^ low
        a = rest
        while True:
            blk = low | a
            for t in trees_on(blk):
                rec(rem ^ blk, acc + t)
            if a == 0:
                break
            a = (a - 1) & rest

    rec((1 << n) - 1, ())
    return out


def labelled_trees_stream(n):
    full = (1 << n) - 1
    rest = full ^ 1
    a = rest
    while True:
        b = rest ^ a
        if b:
            for ta in trees_on(1 | a):
                for tb in trees_on(b):
                    yield ta + tb + (full,)
        if a == 0:
            break
        a = (a - 1) & rest


def components(n, key):
    """Leaf sets of the components (maximal leaf sets, singletons included)."""
    roots, covered = [], 0
    for D in sorted(key, key=POP.__getitem__, reverse=True):
        if D & covered == 0:
            roots.append(D)
            covered |= D
    for i in range(n):
        if not (covered >> i) & 1:
            roots.append(1 << i)
    return roots


def partition_of(comps):
    return tuple(sorted((POP[c] for c in comps), reverse=True))


def forest_shape(n, key):
    """Canonical shape of a labelled workspace; raises if key is not a binary forest."""
    top = list(range(n))
    strs = ["x"] * n
    masks = [1 << i for i in range(n)]
    for D in sorted(key, key=POP.__getitem__):
        kids = set()
        m = D
        while m:
            low = m & -m
            kids.add(top[low.bit_length() - 1])
            m ^= low
        if len(kids) != 2:
            raise ValueError("not a binary forest")
        a, b = kids
        if masks[a] | masks[b] != D:
            raise ValueError("not laminar")
        nid = len(strs)
        strs.append(join(strs[a], strs[b]))
        masks.append(D)
        m = D
        while m:
            low = m & -m
            top[low.bit_length() - 1] = nid
            m ^= low
    return tuple(sorted(strs[r] for r in set(top)))


def rep_key(shape, perm):
    """A labelled workspace of the given shape; leaves labelled in DFS order by perm."""
    out = []
    it = iter(perm)

    def build(s):
        if s == "x":
            return 1 << next(it)
        a, b = split_children(s)
        m = build(a) | build(b)
        out.append(m)
        return m

    for s in shape:
        build(s)
    return tuple(sorted(out))


# ----------------------------------------------------------------------------------------
# K from the definitions (bitmask form)

def nf_cin(n, key, comps):
    """For every S in [0, 2^n): |F_S| and the number of components inside S.
    |F_S| = |S| - #(non-singleton leaf sets inside S): each maximal subtree inside S with
    k leaves holds k - 1 of them."""
    S = SALL[n]
    if key:
        C = np.array(key, dtype=np.int64)
        nF = PCN[n] - ((S[:, None] & C) == C).sum(1)
    else:
        nF = PCN[n].copy()
    K = np.array(comps, dtype=np.int64)
    cin = ((S[:, None] & K) == K).sum(1)
    return nF, cin


def term_type(f, ci):
    if f == 1:
        return 0 if ci == 1 else 1      # ID: S is a whole component; else vM
    return 2 if ci == 2 else 3          # EM: both maximal subtrees are components; else SM


def term_target(full, key, S, f):
    """Leaf sets of F_S u R_S (|F_S| = 1) or M(A, B) u R_S (|F_S| = 2)."""
    notS = full ^ S
    out = set()
    for D in key:
        if D & S == D:
            out.add(D)                  # inside the left channel
        else:
            d = D & notS                # restriction to the leaves outside S
            if d & (d - 1):
                out.add(d)
    if f == 2:
        out.add(S)                      # the new root of M(A, B)
    return tuple(sorted(out))


def terms_fast(n, key, comps=None):
    """Terms (S, type, result, coproduct cost) of K at one labelled workspace; the cost is
    |F_S| + |R_S| - 1, where |R_S| = the number of components not inside S (section 2)."""
    full = (1 << n) - 1
    if comps is None:
        comps = components(n, key)
    b = len(comps)
    nF, cin = nf_cin(n, key, comps)
    sel = np.flatnonzero((nF == 1) | (nF == 2))
    out = []
    for S, f, ci in zip(sel.tolist(), nF[sel].tolist(), cin[sel].tolist()):
        out.append((S, term_type(f, ci), term_target(full, key, S, f), f + (b - ci) - 1))
    return out


def coproduct_cost_ok(n, ty, target, c, b):
    """Section 4 on one term: its coproduct cost c (counted from the channels) equals
    (b0(y) - 1) + [EM or SM], y the result (b0(y) = n - its number of non-singleton leaf
    sets), and, from a workspace with b components, b - 1 for ID and EM, b for vM, b or
    b + 1 for SM."""
    by = n - len(target)
    rule = c == b - 1 if ty in (0, 2) else (c == b if ty == 1 else c in (b, b + 1))
    return c == (by - 1) + (ty >= 2) and rule


def shape_counts(n, key, tally=None):
    """Counter (type, target shape) -> number of terms, for one labelled workspace. With
    tally (a Counter), also counts the terms and those breaking coproduct_cost_ok."""
    cnt = Counter()
    b = len(components(n, key)) if tally is not None else 0
    for _, ty, tk, c in terms_fast(n, key):
        cnt[(ty, forest_shape(n, tk))] += 1
        if tally is not None:
            tally["terms"] += 1
            tally["bad"] += not coproduct_cost_ok(n, ty, tk, c, b)
    return cnt


# ----------------------------------------------------------------------------------------
# K from the definitions (literal form: nested trees, used to cross-check the bitmask form)
# a tree is an int (leaf label) or a frozenset of its two subtrees

def key_to_forest(n, key):
    tops = {1 << i: i for i in range(n)}
    for D in sorted(key, key=POP.__getitem__):
        kids = [m for m in tops if m & D]
        assert len(kids) == 2 and kids[0] | kids[1] == D
        tops[D] = frozenset(tops.pop(m) for m in kids)
    return frozenset(tops.values())


def _clusters(T, acc):
    if isinstance(T, int):
        return 1 << T
    m = 0
    for c in T:
        m |= _clusters(c, acc)
    acc.append(m)
    return m


def forest_to_key(F):
    acc = []
    for T in F:
        _clusters(T, acc)
    return tuple(sorted(acc))


@lru_cache(None)
def lit_leaves(T):
    if isinstance(T, int):
        return frozenset([T])
    a, b = tuple(T)
    return lit_leaves(a) | lit_leaves(b)


def lit_maxsub(T, S):
    """Maximal subtrees of T whose leaf sets lie inside S."""
    if lit_leaves(T) <= S:
        return [T]
    if isinstance(T, int):
        return []
    return [x for c in T for x in lit_maxsub(c, S)]


def lit_restrict(T, U):
    """Delete the vertices with no descendant leaf in U, then suppress unary vertices."""
    if isinstance(T, int):
        return T if T in U else None
    kids = [r for r in (lit_restrict(c, U) for c in T) if r is not None]
    if not kids:
        return None
    if len(kids) == 1:
        return kids[0]
    return frozenset(kids)


def lit_terms(F, n):
    """(S, type, result, coproduct cost |F_S| + |R_S| - 1) from the two channels as lists."""
    out = []
    for Sm in range(1 << n):
        S = frozenset(i for i in range(n) if (Sm >> i) & 1)
        FS = [x for T in F for x in lit_maxsub(T, S)]
        RS = [lit_restrict(T, lit_leaves(T) - S) for T in F if not lit_leaves(T) <= S]
        if len(FS) == 1:
            ty = 0 if FS[0] in F else 1
            res = frozenset([FS[0]] + RS)
        elif len(FS) == 2:
            ty = 2 if (FS[0] in F and FS[1] in F) else 3
            res = frozenset([frozenset(FS)] + RS)
        else:
            continue
        out.append((Sm, ty, forest_to_key(res), len(FS) + len(RS) - 1))
    return out


def lit_delete(T, cut):
    """Remove the subtrees rooted at the vertices in cut, then suppress unary vertices."""
    if T in cut:
        return None
    if isinstance(T, int):
        return T
    kids = [r for r in (lit_delete(c, cut) for c in T) if r is not None]
    if not kids:
        return None
    if len(kids) == 1:
        return kids[0]
    return frozenset(kids)


def xiao_cut_terms(T):
    """[Xia26] Def. 2.1: cuts C = sets of edges (named by their lower vertex) with no two
    on one root-to-leaf path and no two with the same parent; term = (subtrees below C,
    remainder); plus the term T (x) 1."""
    verts = []

    def walk(v, parent):
        if parent is not None:
            verts.append((v, parent))
        if not isinstance(v, int):
            for c in v:
                walk(c, v)

    walk(T, None)
    out = Counter()
    m = len(verts)
    for mask in range(1 << m):
        C = [verts[i] for i in range(m) if (mask >> i) & 1]
        ok = len({id(p) for _, p in C}) == len(C)
        if ok:
            for (v, _), (w, _) in itertools.combinations(C, 2):
                if lit_leaves(v) & lit_leaves(w):      # nested = on one root-to-leaf path
                    ok = False
                    break
        if ok:
            out[(frozenset(v for v, _ in C), lit_delete(T, {v for v, _ in C}))] += 1
    out[(frozenset([T]), None)] += 1
    return out


def subset_terms_tree(T):
    L = lit_leaves(T)
    out = Counter()
    for r in range(len(L) + 1):
        for S in itertools.combinations(sorted(L), r):
            S = frozenset(S)
            out[(frozenset(lit_maxsub(T, S)), lit_restrict(T, L - S))] += 1
    return out


# ----------------------------------------------------------------------------------------
# Perron-Frobenius helpers

def pf_dense(M, max_steps=2000):
    """PF eigenvalue, right / left eigenvectors and stationary law of a small nonnegative
    irreducible matrix. Works on the diagonally balanced matrix B = D^-1 M D (no underflow
    when the weights span hundreds of orders of magnitude): LAPACK eig, then power steps
    until the componentwise Collatz-Wielandt bracket stops shrinking (each step recomputes
    tiny components as positive combinations of larger ones). Returns lam, eta and psi in
    the original basis (each summing to 1), pi = psi*eta normalised (computed in the
    balanced basis), and a bracket lo <= lam <= hi (right and left Collatz-Wielandt)."""
    B, (s, _) = sla.matrix_balance(M, permute=False, separate=True)
    w, vl, vr = sla.eig(B, left=True, right=True)
    k = int(np.argmax(w.real))
    eta = np.real(vr[:, k]).copy()
    psi = np.real(vl[:, k]).copy()
    eta /= eta.sum()
    psi /= psi.sum()
    best, stall = None, 0
    for _ in range(max_steps):
        Be, pB = B @ eta, psi @ B
        if (eta > 0).all() and (psi > 0).all():
            lam = float(psi @ Be / (psi @ eta))
            r, l = Be / eta, pB / psi
            width = max(r.max() - r.min(), l.max() - l.min()) / lam
            if best is None or width < 0.5 * best[0]:
                best = (width, lam, eta, psi, max(r.min(), l.min()), min(r.max(), l.max()))
                stall = 0
            else:
                stall += 1
            if width < 1e-14 or stall >= 25:
                break
        eta, psi = Be / Be.sum(), pB / pB.sum()
    if best is None:
        raise ArithmeticError("no positive PF vectors found")
    _, lam, eta_b, psi_b, lo, hi = best
    pi = psi_b * eta_b
    pi /= pi.sum()
    eta = s * eta_b
    psi = psi_b / s
    return lam, eta / eta.sum(), psi / psi.sum(), pi, float(lo), float(hi)


class LogMatrix:
    """A nonnegative matrix stored as the logarithms of its entries (COO), with products
    done in the log domain, so that weights such as t^66 and eigenvector entries such as
    1e-396 never underflow. Every row and every column must have an entry (irreducible)."""

    def __init__(self, m, rows, cols, logw):
        o = np.lexsort((cols, rows))
        self.R, self.C, self.LR = rows[o], cols[o], logw[o]
        self.sr = np.flatnonzero(np.r_[True, self.R[1:] != self.R[:-1]])
        o = np.lexsort((rows, cols))
        self.Cc, self.Rc, self.LC = cols[o], rows[o], logw[o]
        self.sc = np.flatnonzero(np.r_[True, self.Cc[1:] != self.Cc[:-1]])
        if len(self.sr) != m or len(self.sc) != m:
            raise ValueError("a row or a column without entries")

    def right(self, lx):                         # log(W x)
        a = self.LR + lx[self.C]
        mx = np.maximum.reduceat(a, self.sr)
        return mx + np.log(np.add.reduceat(np.exp(a - mx[self.R]), self.sr))

    def left(self, lp):                          # log(p W)
        a = self.LC + lp[self.Rc]
        mx = np.maximum.reduceat(a, self.sc)
        return mx + np.log(np.add.reduceat(np.exp(a - mx[self.Cc]), self.sc))


def polish_log(lx, mul, min_steps, max_steps=600):
    """Power steps in the log domain until the Collatz-Wielandt bracket stops shrinking;
    returns the best vector and its bracket lo <= lam <= hi."""
    best, stall = None, 0
    for k in range(max_steps):
        ly = mul(lx)
        lr = ly - lx
        width = float(-np.expm1(lr.min() - lr.max()))       # (hi - lo) / hi
        if not np.isfinite(width):
            width = np.inf
        if best is None or width < 0.5 * best[0]:
            best, stall = (width, lx, float(lr.min()), float(lr.max())), 0
        else:
            stall += 1
        lx = ly - ly.max()
        if k >= min_steps and (width < 1e-14 or stall >= 8):
            break
    _, lx, lo, hi = best
    return lx, math.exp(lo), math.exp(hi)


def _merge_log(y, lold):
    """Logs of a solve's significant entries; the rest keep the previous polished values."""
    y = np.asarray(y, dtype=float)
    keep = y > 1e-8 * y.max()
    out = lold - lold.max()
    out[keep] = np.log(y[keep] / y.max())
    return out


def _ldelta(a, b):
    a, b = a - np.logaddexp.reduce(a), b - np.logaddexp.reduce(b)
    sig = np.maximum(a, b) > -30.0
    return float(np.abs(a[sig] - b[sig]).max())


def pf_log(m, rows, cols, logw, depth, max_its=80):
    """PF eigenvalue and stationary law of a nonnegative irreducible matrix given by the logs
    of its entries. Noda iteration: inverse iteration (dense LU) with the shift just above a
    Collatz-Wielandt upper bound, each iterate polished by log-domain power steps (which also
    fix entries far below the double range). It stops when the bracket is tight (1e-13) AND
    the right and left vectors no longer change (1e-12): with identity terms and small t the
    eigenvalues cluster near lambda, and a tight bracket alone does not pin the vectors down.
    Returns lam, lo, hi, pi, converged, iterations, log eta, log psi."""
    L = LogMatrix(m, rows, cols, logw)
    W = np.zeros((m, m))
    np.add.at(W, (rows, cols), np.exp(logw))
    ms = 3 * depth + 5
    lx, rlo, rhi = polish_log(np.zeros(m), L.right, ms)
    lp, llo, lhi = polish_log(np.zeros(m), L.left, ms)
    dx = dp = np.inf
    converged, its = False, 0
    for its in range(1, max_its + 1):
        hi, lo = min(rhi, lhi), max(rlo, llo)
        if hi - lo <= 1e-13 * hi and dx < 1e-12 and dp < 1e-12:
            converged = True
            break
        A = np.negative(W)
        A[np.diag_indices(m)] += hi * (1 + 1e-12)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            lu = sla.lu_factor(A, overwrite_a=True, check_finite=False)
            y = sla.lu_solve(lu, np.exp(lx - lx.max()), check_finite=False)
            z = sla.lu_solve(lu, np.exp(lp - lp.max()), trans=1, check_finite=False)
        del lu, A
        if not (np.isfinite(y).all() and np.isfinite(z).all()):
            break
        nx, rlo, rhi = polish_log(_merge_log(y if y.sum() > 0 else -y, lx), L.right, ms)
        nq, llo, lhi = polish_log(_merge_log(z if z.sum() > 0 else -z, lp), L.left, ms)
        dx, dp = _ldelta(nx, lx), _ldelta(nq, lp)
        lx, lp = nx, nq
    del W
    lo, hi = max(rlo, llo), min(rhi, lhi)
    b = lp + lx
    lam = math.exp(float(np.logaddexp.reduce(lp + L.right(lx)) - np.logaddexp.reduce(b)))
    pi = np.exp(b - np.logaddexp.reduce(b))
    return lam, lo, hi, pi, converged, its, lx, lp


def pf_tree_reduced(m, rows, cols, logw, tree, max_its=60):
    """PF eigenvalue and right / left eigenvectors of A_t for variant K at small t, by
    reduction to the trees. Every tree has one identity term of weight t^0 = 1 and no other
    term to a tree (claim (C), section [5]), so in the order (trees T, other workspaces F)
        A = [[I, A_TF], [A_FT, A_FF]]        (the tree block must be exactly I: checked).
    With G(lam) = (lam I - A_FF)^-1, the eigen-equations become
        (lam - 1) eta_T = S(lam) eta_T,  S(lam) = A_TF G(lam) A_FT,  eta_F = G(lam) A_FT eta_T,
        (lam - 1) psi_T = psi_T S(lam),  psi_F = psi_T A_TF G(lam),
    and lam is the fixed point of lam = 1 + rho(S(lam)) (rho and the vectors by pf_dense).
    S carries the O(t^2) dynamics between trees by itself, whereas in A it sits next to the
    identity, where double precision resolves it only to about 1e-16 / t^2. For t <= 1e-2,
    lam I - A_FF is a diagonally dominant M-matrix: its LU needs no pivoting (checked), and
    every product and substitution adds nonnegative terms only, so entries near 1e-180 keep
    their relative accuracy (entries below the double range come out as 0). The iteration
    starts at lam = 1 < lambda and contracts by about (2n - 2) t^2 per step.
    Returns lam, eta, psi (on all m states, each summing to 1 on the trees), converged."""
    W = np.zeros((m, m))
    np.add.at(W, (rows, cols), np.exp(logw))
    Ti, Fi = np.flatnonzero(tree), np.flatnonzero(~tree)
    if not np.array_equal(W[np.ix_(Ti, Ti)], np.eye(len(Ti))):
        raise ValueError("the tree block of A_t is not the identity")
    ATF, AFT, AFF = W[np.ix_(Ti, Fi)], W[np.ix_(Fi, Ti)], W[np.ix_(Fi, Fi)]
    del W
    f = len(Fi)
    lam, conv = 1.0, False
    for _ in range(max_its):
        M = np.negative(AFF)
        M[np.diag_indices(f)] += lam
        lu = sla.lu_factor(M, overwrite_a=True, check_finite=False)
        X = sla.lu_solve(lu, AFT, check_finite=False)
        mu, eS, pS, _, _, _ = pf_dense(ATF @ X)
        new, old = 1.0 + mu, lam
        lam = new
        if abs(new - old) <= 1e-15 * new:
            conv = bool((lu[1] == np.arange(f)).all())
            break
    eta, psi = np.empty(m), np.empty(m)
    eta[Ti], eta[Fi] = eS, X @ eS
    psi[Ti], psi[Fi] = pS, sla.lu_solve(lu, ATF.T @ pS, trans=1, check_finite=False)
    return lam, eta, psi, conv


def pf_decimal(m, rows, cols, counts, expo, t_str, prec=60, max_its=80):
    """PF eigenvalue and stationary law of A_t = sum over terms of count * t^expo, in
    prec-digit decimal arithmetic with t = Decimal(t_str) (exact): Noda iteration for the
    right and for the left vector (the shift is the Collatz-Wielandt upper bound of the
    current vector; Gaussian elimination with partial pivoting). No floating point and no
    LAPACK; it stops when the bracket's relative width is below 10^(15 - prec). Returns lam
    (float: the middle of the right bracket), the larger relative bracket width, pi (floats,
    pi = psi eta normalised) and converged."""
    from decimal import Decimal, localcontext
    with localcontext() as ctx:
        ctx.prec = prec
        t, zero = Decimal(t_str), Decimal(0)
        right = [dict() for _ in range(m)]          # rows of A
        left = [dict() for _ in range(m)]           # rows of A transposed
        for r, c, k, e in zip(rows.tolist(), cols.tolist(), counts.tolist(), expo.tolist()):
            v = Decimal(int(k)) * t ** int(e)
            right[r][c] = right[r].get(c, zero) + v
            left[c][r] = left[c].get(r, zero) + v
        tol = Decimal(10) ** (15 - prec)

        def solve(B, sig, x):                       # (sig I - B) y = x
            a = [[zero] * m + [x[i]] for i in range(m)]
            for i in range(m):
                for j, v in B[i].items():
                    a[i][j] -= v
                a[i][i] += sig
            for k in range(m):
                p = max(range(k, m), key=lambda i: abs(a[i][k]))
                a[k], a[p] = a[p], a[k]
                ak, piv = a[k], a[k][k]
                for i in range(k + 1, m):
                    ai = a[i]
                    if ai[k]:
                        g = ai[k] / piv
                        for j in range(k, m + 1):
                            ai[j] -= g * ak[j]
            y = [zero] * m
            for i in range(m - 1, -1, -1):
                ai = a[i]
                y[i] = (ai[m] - sum(ai[j] * y[j] for j in range(i + 1, m))) / ai[i]
            return y

        def noda(B):
            x = [Decimal(1)] * m
            lo = hi = zero
            for _ in range(max_its):
                q = [sum(v * x[j] for j, v in B[i].items()) / x[i] for i in range(m)]
                lo, hi = min(q), max(q)
                if hi - lo <= tol * hi:
                    return x, lo, hi, True
                y = solve(B, hi, x)
                s = sum(y)
                x = [v / s for v in y]
                if min(x) <= 0:
                    break
            return x, lo, hi, False

        eta, lo, hi, c1 = noda(right)
        psi, lo2, hi2, c2 = noda(left)
        w = [p * e for p, e in zip(psi, eta)]
        s = sum(w)
        width = max((hi - lo) / hi, (hi2 - lo2) / hi2)
        return float((lo + hi) / 2), float(width), np.array([float(v / s) for v in w]), c1 and c2


class LumpedAcc:
    """Lumped counts as integer arrays over a fixed shape list (much smaller than Counters
    of shape tuples): source shape R, target shape C, move type T, number of terms N."""

    def __init__(self, shapes):
        self.shapes = list(shapes)
        self.sid = {s: i for i, s in enumerate(self.shapes)}
        self.R, self.C, self.T, self.N = array("i"), array("i"), array("b"), array("q")

    def add(self, s, counter):
        i = self.sid[s]
        for (ty, s2), c in counter.items():
            self.R.append(i)
            self.C.append(self.sid[s2])
            self.T.append(ty)
            self.N.append(c)

    def done(self):
        def conv(a, dt):
            return np.frombuffer(a, dtype=dt).astype(np.int64)

        return {"shapes": self.shapes, "R": conv(self.R, np.int32), "C": conv(self.C, np.int32),
                "T": conv(self.T, np.int8), "N": conv(self.N, np.int64)}


def cw_bounds(Mv, v):
    r = Mv / v
    return float(r.min()), float(r.max())


def scc_spectral_radius(G):
    """Spectral radius of a nonnegative sparse matrix: max over its strongly connected
    blocks (block-triangular form); each irreducible block gets a Collatz-Wielandt bracket.
    Returns (rho, lower, upper)."""
    m = G.shape[0]
    if m == 0:
        return 0.0, 0.0, 0.0
    G = sp.csr_matrix(G)
    ncomp, lab = connected_components(G, directed=True, connection="strong")
    lo = hi = best = 0.0
    for c in range(ncomp):
        idx = np.flatnonzero(lab == c)
        blk = G[idx][:, idx].toarray()
        if len(idx) == 1:
            r = l_ = h_ = float(blk[0, 0])
        else:
            r, _, _, _, l_, h_ = pf_dense(blk)
        best, lo, hi = max(best, r), max(lo, l_), max(hi, h_)
    return best, lo, hi


def closed_classes(G, names):
    G = sp.csr_matrix(G)
    ncomp, lab = connected_components(G, directed=True, connection="strong")
    coo = G.tocoo()
    leaving = {int(lab[r]) for r, c, v in zip(coo.row, coo.col, coo.data)
               if v != 0 and lab[r] != lab[c]}
    return [sorted(names[i] for i in np.flatnonzero(lab == c))
            for c in range(ncomp) if c not in leaving]


def strongly_connected(G):
    return connected_components(sp.csr_matrix(G), directed=True, connection="strong")[0] == 1


# ----------------------------------------------------------------------------------------
# results files

def load_lumped(n):
    with open(os.path.join(RES, "lumped", f"n{n:02d}.json")) as f:
        d = json.load(f)
    return d, [tuple(s) for s in d["shapes"]]


def json_counts(d, shapes, i):
    out = Counter()
    for tname, m in d["counts"][i].items():
        for j, c in m.items():
            if c:
                out[(TCODE[tname], shapes[int(j)])] += c
    return out


def counter_diff(a, b, limit=4):
    keys = sorted(set(a) | set(b), key=str)
    diffs = [(k, a.get(k, 0), b.get(k, 0)) for k in keys if a.get(k, 0) != b.get(k, 0)]
    return "; ".join(f"{TYP[k[0]]}->{k[1]}: mine {x}, file {y}" for k, x, y in diffs[:limit])


# ----------------------------------------------------------------------------------------
# [1] lumped counts

def build_labelled(n, keep_all_terms):
    """K on every labelled workspace of X_n. Keeps the terms (source, target, type,
    coproduct cost) of all workspaces (keep_all_terms) or of trees only, and the EM target
    of each 2-component workspace. The coproduct cost of every term (kept or not) is
    counted from its channels, |F_S| + |R_S| - 1, and tested with coproduct_cost_ok."""
    X = workspaces(n)
    N = len(X)
    index = {k: i for i, k in enumerate(X)}
    full = (1 << n) - 1
    shapes = [forest_shape(n, k) for k in X]
    comps = [components(n, k) for k in X]
    part = [partition_of(c) for c in comps]
    ref, nonlump, invalid = {}, 0, 0
    em_target = {}
    src, dst, typ, cop = array("i"), array("i"), array("b"), array("b")
    cop_tally = Counter()
    for i, k in enumerate(X):
        nF, cin = nf_cin(n, k, comps[i])
        sel = np.flatnonzero((nF == 1) | (nF == 2))
        b = len(comps[i])
        keep = keep_all_terms or b == 1
        cnt = Counter()
        for S, f, ci in zip(sel.tolist(), nF[sel].tolist(), cin[sel].tolist()):
            ty = term_type(f, ci)
            j = index.get(term_target(full, k, S, f))
            if j is None:
                invalid += 1
                continue
            cnt[(ty, shapes[j])] += 1
            c = f + (b - ci) - 1                  # |F_S| + |R_S| - 1
            cop_tally["terms"] += 1
            cop_tally["bad"] += not coproduct_cost_ok(n, ty, X[j], c, b)
            cop_tally[(ty, c - b)] += 1
            if keep:
                src.append(i)
                dst.append(j)
                typ.append(ty)
                cop.append(c)
            if ty == 2 and b == 2:
                em_target[i] = j
        r = ref.get(shapes[i])
        if r is None:
            ref[shapes[i]] = cnt
        elif r != cnt:
            nonlump += 1
    return dict(n=n, X=X, index=index, shapes=shapes, comps=comps, part=part, ref=ref,
                orbits=Counter(shapes), nonlump=nonlump, invalid=invalid,
                em_target=em_target, src=np.frombuffer(src, dtype=np.int32).astype(np.int64),
                dst=np.frombuffer(dst, dtype=np.int32).astype(np.int64),
                typ=np.frombuffer(typ, dtype=np.int8).astype(np.int64),
                cop=np.frombuffer(cop, dtype=np.int8).astype(np.int64), cop_tally=cop_tally,
                all_terms=keep_all_terms)


def claim_c_counts(L):
    """(labelled trees, terms from trees, terms of K-circle from a tree to a tree)."""
    trees = {i for i, c in enumerate(L["comps"]) if len(c) == 1}
    bad = tot = 0
    for x, y, ty in zip(L["src"].tolist(), L["dst"].tolist(), L["typ"].tolist()):
        if x in trees:
            tot += 1
            if y in trees and ty != 0:
                bad += 1
    return len(trees), tot, bad


def section1(args, store):
    head("[1] lumped counts: results/lumped/nNN.json")
    known_W = [1, 1, 1, 2, 3, 6, 11, 23, 46, 98, 207, 451, 983, 2179]
    check(all(len(tree_shapes(k)) == known_W[k - 1] for k in range(1, 15)),
          "[1] shape generator: tree shapes per n = Wedderburn-Etherington 1,1,1,2,3,6,...,2179")
    known_X = [1, 2, 7, 37, 266, 2431]
    check([n_workspaces(m) for m in range(1, 7)] == known_X,
          "[1] |X_n| recurrence gives 2, 7, 37, 266, 2431 for n = 2..6 (PROBLEM.md section 1)")

    # (a) shape lists, orbit sizes and their sums, for every file
    bad = []
    for n in range(2, NMAX + 1):
        d, shapes = load_lumped(n)
        mine = forest_shapes(n)
        probs = []
        if d.get("n") != n:
            probs.append("field n")
        if len(shapes) != len(set(shapes)) or set(shapes) != set(mine):
            probs.append("shape list")
        orb = d["orbit_size"]
        if len(orb) != len(shapes) or len(d["counts"]) != len(shapes):
            probs.append("list lengths")
        else:
            if any(orb[i] != orbit_size(n, s) for i, s in enumerate(shapes)):
                probs.append("orbit sizes")
            if sum(orb) != n_workspaces(n):
                probs.append("sum of orbits != |X_n|")
            if sum(o for o, s in zip(orb, shapes) if len(s) == 1) != n_trees(n):
                probs.append("tree orbits != (2n-3)!!")
            combs = [s for s in tree_shapes(n) if is_comb_shape(s)]
            if combs != [comb_string(n)] or orbit_size(n, (comb_string(n),)) != (
                    math.factorial(n) // 2):
                probs.append("combs")
        if probs:
            bad.append(f"n={n}: " + ", ".join(probs))
        del d
        gc.collect()
    check(not bad, "[1] n=2..14: shape list = all forest shapes, orbit sizes = n!/|Aut|, "
          "sum = |X_n|, tree orbits sum to (2n-3)!!, one comb shape with n!/2 labellings",
          "; ".join(bad) if bad else "")

    # (b) cross-checks of the construction
    t0 = time.time()
    mism, ntr = 0, 0
    for n in range(2, 6):
        for key in workspaces(n):
            comps = components(n, key)
            if len(comps) != 1:
                continue
            T = next(iter(key_to_forest(n, key)))
            ntr += 1
            if xiao_cut_terms(T) != subset_terms_tree(T):
                mism += 1
    for n in (6, 7):
        for s in tree_shapes(n):
            T = next(iter(key_to_forest(n, rep_key((s,), list(range(n))))))
            ntr += 1
            if xiao_cut_terms(T) != subset_terms_tree(T):
                mism += 1
    check(mism == 0, "[1] terms indexed by S = [Xia26] Def. 2.1 cuts (+ T(x)1): all labelled "
          "trees n<=5, one tree per shape n=6,7", f"{ntr} trees, {mism} mismatches, "
          f"{time.time() - t0:.1f}s")

    t0 = time.time()
    mism, npairs = 0, 0
    for n in range(2, args.literal_nmax + 1):
        for key in workspaces(n):
            F = key_to_forest(n, key)
            a = sorted(lit_terms(F, n))
            b = sorted(terms_fast(n, key))
            npairs += 1 << n
            if a != b:
                mism += 1
        lit_leaves.cache_clear()
    check(mism == 0, f"[1] literal tree surgery = bitmask construction on every workspace and "
          f"every S, n<=={args.literal_nmax} (type, result, coproduct cost |F_S|+|R_S|-1)"
          .replace("<==", "<="),
          f"{npairs} (workspace, S) pairs, {mism} workspaces differ, {time.time() - t0:.1f}s")

    # (c) every labelled workspace, n = 2..7
    store["lab"] = {}
    store["lumped"] = {}
    cop_tally = Counter()
    for n in range(2, 8):
        t0 = time.time()
        L = build_labelled(n, keep_all_terms=(n <= 6))
        d, shapes = load_lumped(n)
        probs = []
        if len(L["X"]) != n_workspaces(n):
            probs.append(f"|X_n| enumerated {len(L['X'])}")
        if L["invalid"]:
            probs.append(f"{L['invalid']} targets outside X_n")
        if L["nonlump"]:
            probs.append(f"{L['nonlump']} workspaces break row-lumpability")
        ndiff = 0
        for i, s in enumerate(shapes):
            if L["orbits"].get(s, 0) != d["orbit_size"][i]:
                probs.append(f"orbit of {s}: enumerated {L['orbits'].get(s, 0)}")
            mine = L["ref"].get(s, Counter())
            theirs = json_counts(d, shapes, i)
            if mine != theirs:
                ndiff += 1
                if ndiff <= 3:
                    probs.append(f"{s}: {counter_diff(mine, theirs)}")
        if ndiff:
            probs.append(f"{ndiff} shapes with different counts")
        check(not probs, f"[1] n={n}: K on all {len(L['X'])} labelled workspaces, all 2^{n} "
              f"subsets each; counts per (shape, type, target shape) = file, row-lumpable",
              "; ".join(probs) if probs else f"{len(shapes)} shapes, {time.time() - t0:.1f}s")
        store["lab"][n] = L
        cop_tally.update(L.pop("cop_tally"))
        acc = LumpedAcc(sorted(shapes))
        for s in shapes:
            acc.add(s, L["ref"][s])
        store["lumped"][n] = acc.done()
        store.setdefault("claimC", {})[n] = claim_c_counts(L)
        del d
        gc.collect()
    bname = {-1: "b-1", 0: "b", 1: "b+1"}
    by_type = ", ".join(f"{TYP[ty]} {bname[d]}: {cop_tally[(ty, d)]}"
                        for ty in range(4) for d in (-1, 0, 1) if cop_tally[(ty, d)])
    check(cop_tally["terms"] > 0 and cop_tally["bad"] == 0,
          "[1] coproduct cost c = |F_S| + |R_S| - 1 (counted from the channels) = (b0(y) - 1) + "
          "[EM or SM], and from b components = b - 1 (ID, EM), b (vM), b or b + 1 (SM): every "
          "term of every labelled workspace, n = 2..7 (section 4)",
          f"{cop_tally['terms']} terms, {cop_tally['bad']} break it; terms by (move, c): {by_type}")

    # (d) n = 8..14 from labelled representatives
    rng = random.Random(args.seed)
    rep_tally = Counter()
    for n in range(8, NMAX + 1):
        t0 = time.time()
        d, shapes = load_lumped(n)
        sidx = {s: i for i, s in enumerate(shapes)}
        allsh = sorted(forest_shapes(n))
        full_run = n <= max(9, min(args.table_nmax, LOG_NMAX))
        pick = allsh if full_run else rng.sample(allsh, min(args.sample, len(allsh)))
        probs, ndiff, nl = [], 0, 0
        acc = LumpedAcc(allsh) if full_run else None
        for s in pick:
            p1 = list(range(n))
            rng.shuffle(p1)
            p2 = list(range(n))
            rng.shuffle(p2)
            k1, k2 = rep_key(s, p1), rep_key(s, p2)
            assert forest_shape(n, k1) == s and forest_shape(n, k2) == s
            c1, c2 = shape_counts(n, k1, rep_tally), shape_counts(n, k2)
            if c1 != c2:
                nl += 1
            theirs = json_counts(d, shapes, sidx[s])
            if c1 != theirs:
                ndiff += 1
                if ndiff <= 3:
                    probs.append(f"{s}: {counter_diff(c1, theirs)}")
            if acc is not None:
                acc.add(s, c1)
        if nl:
            probs.append(f"{nl} shapes whose two labellings differ")
        if ndiff:
            probs.append(f"{ndiff} shapes with different counts")
        lit_pick = rng.sample(pick, min(args.literal_sample, len(pick)))
        lit_bad = 0
        for s in lit_pick:                     # literal construction on a few shapes, all S
            p = list(range(n))
            rng.shuffle(p)
            k = rep_key(s, p)
            if sorted(lit_terms(key_to_forest(n, k), n)) != sorted(terms_fast(n, k)):
                lit_bad += 1
            lit_leaves.cache_clear()
        if lit_bad:
            probs.append(f"literal construction differs on {lit_bad} of {len(lit_pick)} shapes")
        what = f"all {len(pick)} shapes" if full_run else f"sample of {len(pick)}/{len(allsh)} shapes"
        check(not probs, f"[1] n={n}: {what}, two random labellings each, all 2^{n} subsets; "
              f"counts = file; literal = bitmask construction on {len(lit_pick)} of them",
              "; ".join(probs) if probs else f"{time.time() - t0:.1f}s")
        if acc is not None:
            store["lumped"][n] = acc.done()
        del d, acc
        gc.collect()
    check(rep_tally["terms"] > 0 and rep_tally["bad"] == 0,
          "[1] the same coproduct-cost identities on every term of the representatives above "
          "(first labelling), n = 8..14", f"{rep_tally['terms']} terms, {rep_tally['bad']} break them")


# ----------------------------------------------------------------------------------------
# [2] validation against [MS25]

def ms25_targets(F):
    """Operations of the 2025 chain from a literal workspace F (section 5)."""
    comps = list(F)
    out = []
    for i in range(len(comps)):                                  # EM
        for j in range(i + 1, len(comps)):
            rest = [c for k, c in enumerate(comps) if k not in (i, j)]
            out.append(frozenset(rest + [frozenset([comps[i], comps[j]])]))
    for T in comps:                                              # IM
        L = lit_leaves(T)
        if len(L) < 3:
            continue
        kids = set(T)
        stack = list(T)
        while stack:
            v = stack.pop()
            if not isinstance(v, int):
                stack.extend(v)
            if v in kids:
                continue
            newT = frozenset([v, lit_restrict(T, L - lit_leaves(v))])
            out.append(frozenset([c for c in comps if c != T] + [newT]))
    leaves = sorted(set().union(*(lit_leaves(T) for T in comps)))
    for x, y in itertools.combinations(leaves, 2):               # minimal SM
        if x in F and y in F:
            continue                                             # both single-leaf components
        if frozenset([x, y]) in F:
            continue                                             # a cherry component
        xy = frozenset([x, y])
        rest = [lit_restrict(T, lit_leaves(T) - xy) for T in comps if not lit_leaves(T) <= xy]
        out.append(frozenset(rest + [frozenset([x, y])]))
    return out


def lit_partition(F):
    return tuple(sorted((len(lit_leaves(T)) for T in F), reverse=True))


def exact_cw_small(M, v):
    """Exact Collatz-Wielandt bracket of an integer matrix with a positive rational vector."""
    vf = [Fraction(float(x)) for x in v]
    r = [sum(Fraction(int(M[i][j])) * vf[j] for j in range(len(vf))) / vf[i]
         for i in range(len(vf))]
    return min(r), max(r)


def section2(store):
    head("[2] validation: section 5 and results/validation.json")
    with open(os.path.join(RES, "validation.json")) as f:
        vj = json.load(f)
    P4 = [(2, 1, 1), (2, 2), (3, 1), (4,)]
    Lam = {p: 0 for p in P4}
    rows_d, rows_m = {}, {}
    const_d = const_m = True
    for key in workspaces(4):
        if not key:
            continue                                             # 1^4 is not in the 2025 chain
        F = key_to_forest(4, key)
        p = lit_partition(F)
        Lam[p] += 1
        ops = ms25_targets(F)
        rd = Counter(lit_partition(G) for G in set(ops))
        rm = Counter(lit_partition(G) for G in ops)
        rd = tuple(rd.get(q, 0) for q in P4)
        rm = tuple(rm.get(q, 0) for q in P4)
        if p in rows_d:
            const_d &= rows_d[p] == rd
            const_m &= rows_m[p] == rm
        else:
            rows_d[p], rows_m[p] = rd, rm
    target = [[4, 1, 2, 0], [4, 0, 0, 1], [3, 3, 2, 1], [0, 3, 0, 4]]
    M = [list(rows_d[p]) for p in P4]
    check(const_d and M == target and [Lam[p] for p in P4] == [6, 3, 12, 15],
          "[2] 2025 chain at n=4 rebuilt (EM, IM, minimal SM; distinct targets): rows constant "
          "on fibres, lumped matrix = (9.14), fibre sizes 6, 3, 12, 15", f"mine {M}")
    Mm = [list(rows_m[p]) for p in P4]
    exp_m = [row[:] for row in target]
    exp_m[3] = [0, 6, 0, 4]
    check(const_m and Mm == exp_m, "[2] counting operations instead changes only row {4}, "
          "to (0, 6, 0, 4)", f"mine {Mm}")
    check(vj.get("ms25_9_14_reproduced") is True and vj.get("ms25_rows_constant_on_fibres")
          is True, "[2] validation.json flags ms25_9_14_reproduced, ms25_rows_constant_on_fibres "
          "are true, as found here")
    A = np.array(M, dtype=float)
    lam, eta, psi, _, _, _ = pf_dense(A)
    lo, hi = exact_cw_small(M, eta)
    ok = (float(lo) <= lam <= float(hi) and float(hi - lo) < 1e-12 and abs(lam - 6.9656) < 5e-5
          and abs(lam - vj["ms25_lambda"]) <= 1e-9 * lam)
    check(ok, "[2] PF eigenvalue of (9.14): exact rational bracket, ~6.9656 (Lemma 9.5), "
          "= validation.json", f"lambda in [{float(lo):.12f}, {float(hi):.12f}], file "
          f"{vj['ms25_lambda']}")
    Lv = np.array([Lam[p] for p in P4], dtype=float)
    fib = psi * eta / (psi * eta).sum()
    per = fib / Lv
    per /= per.sum()
    paper = [0.5267, 0.3109, 0.1217, 0.0406]
    ok = (max(abs(per - paper)) <= 1e-4
          and max(abs(per - np.array(vj["ms25_9_15_per_forest_normalised_over_partitions"])))
          <= 1e-4 and max(abs(fib - np.array(vj["ms25_fibre_masses"]))) <= 1e-4)
    check(ok, "[2] (9.15) = eta psi / Lambda normalised (tol 1e-4); file per-forest values and "
          "fibre masses (tol 1e-4)", "mine " + ", ".join(f"{x:.5f}" for x in per)
          + "; fibre masses " + ", ".join(f"{x:.5f}" for x in fib))
    lam_m, eta_m, _, _, _, _ = pf_dense(np.array(Mm, dtype=float))
    lo, hi = exact_cw_small(Mm, eta_m)
    check(float(lo) <= vj["ms25_lambda_with_multiplicity"] * (1 + 1e-9) and
          float(hi) >= vj["ms25_lambda_with_multiplicity"] * (1 - 1e-9) and float(hi - lo) < 1e-12,
          "[2] PF eigenvalue of the operation-count matrix = validation.json (exact bracket)",
          f"[{float(lo):.12f}, {float(hi):.12f}], file {vj['ms25_lambda_with_multiplicity']}")

    L = store["lab"][4]
    bal, comb = "((xx)(xx))", comb_string(4)
    cnt = defaultdict(set)
    per_src = Counter()
    for x, y in zip(L["src"].tolist(), L["dst"].tolist()):
        if L["part"][y] == (3, 1):
            per_src[x] += 1
    for i, s in enumerate(L["shapes"]):
        if s in ((bal,), (comb,)):
            cnt[s[0]].add(per_src[i])
    exp = vj["K_terms_into_partition_3_1_from_balanced_and_comb"]
    check(cnt[bal] == {exp["balanced"]} and cnt[comb] == {exp["comb"]} and cnt[bal] == {8}
          and cnt[comb] == {6},
          "[2] n=4 terms of K into partition {3,1}: every labelled balanced tree 8, every comb 6 "
          "(K not lumpable onto partitions) = validation.json",
          f"balanced {sorted(cnt[bal])}, comb {sorted(cnt[comb])}")


# ----------------------------------------------------------------------------------------
# [3] effective.json

def eff_from_lumped(n, Abar, Bbar, t2t):
    """The effective.json fields from lumped A and B (dicts shape -> Counter(shape))."""
    shapes = list(tree_shapes(n))
    sid = {s: i for i, s in enumerate(shapes)}
    orb = [orbit_size(n, (s,)) for s in shapes]
    comb = comb_string(n)
    m = len(shapes)

    def mat(D):
        r, c, v = [], [], []
        for s, cn in D.items():
            for s2, x in cn.items():
                r.append(sid[s])
                c.append(sid[s2])
                v.append(x)
        return sp.csr_matrix((np.array(v, dtype=float), (r, c)), shape=(m, m))

    def indeg(D, j, sources=None):
        tot = Fraction(0)
        for s, cn in D.items():
            if sources is None or s in sources:
                tot += Fraction(orb[sid[s]] * cn.get(shapes[j], 0))
        return tot / orb[j]

    out = {"n": n, "tree_shapes": m, "labelled_trees": n_trees(n),
           "tree_to_tree_terms_without_identity": t2t,
           "A_out_degrees": sorted({sum(Abar[s].values()) for s in shapes}),
           "A_in_degrees": sorted({indeg(Abar, j) for j in range(m)}),
           "A_lumped_strongly_connected": bool(strongly_connected(mat(Abar))),
           "B_comb_out": sum(Bbar[comb].values()),
           "B_comb_out_to_combs": Bbar[comb].get(comb, 0),
           "B_comb_in_from_combs": indeg(Bbar, sid[comb], {comb}),
           "B_comb_in_total": indeg(Bbar, sid[comb]),
           "B_closed_classes": closed_classes(mat(Bbar), shapes)}
    nc = [s for s in shapes if s != comb]
    nid = {s: i for i, s in enumerate(nc)}
    r, c, v = [], [], []
    for s in nc:
        for s2, x in Bbar[s].items():
            if s2 != comb:
                r.append(nid[s])
                c.append(nid[s2])
                v.append(x)
    G = sp.csr_matrix((np.array(v, dtype=float), (r, c)), shape=(len(nc), len(nc)))
    rho, lo, hi = scc_spectral_radius(G)
    out["B_noncomb_spectral_radius"] = rho
    out["_rho_bracket"] = (lo, hi)
    return out


def tree_reps(n, rng):
    """Lumped A and B and the K-circle tree->tree count from one random labelled tree per
    tree shape, with all 2^n subsets S."""
    full = (1 << n) - 1
    Abar, Bbar, t2t_by = {}, {}, {}
    for s in tree_shapes(n):
        perm = list(range(n))
        rng.shuffle(perm)
        key = rep_key((s,), perm)
        nF, cin = nf_cin(n, key, [full])
        isterm = (nF == 1) | (nF == 2)
        ident = (nF == 1) & (cin == 1)
        t2t_by[s] = int((isterm & (cin == 1) & ~ident).sum())  # R_S empty, not identity
        A, B = Counter(), Counter()
        pc = PCN[n]
        for S in np.flatnonzero(isterm & (cin == 0) & ((pc == 1) | (pc == n - 1))).tolist():
            tk = term_target(full, key, S, int(nF[S]))
            assert partition_of(components(n, tk)) == (n - 1, 1)
            back = forest_shape(n, tuple(sorted(tk + (full,))))   # the EM back
            B[back[0]] += 1
        for D in [1 << b for b in range(n)] + [c for c in key if c != full]:
            assert nF[D] == 1 and cin[D] == 0                     # a vM term
            tk = term_target(full, key, D, 1)
            back = forest_shape(n, tuple(sorted(tk + (full,))))
            assert len(back) == 1
            A[back[0]] += 1
        Abar[s], Bbar[s] = A, B
    return Abar, Bbar, t2t_by


def eff_labelled(L):
    """The same fields computed on all labelled trees (n <= 7), from the terms of K."""
    n = L["n"]
    shapes, comps, part, em = L["shapes"], L["comps"], L["part"], L["em_target"]
    comb = comb_string(n)
    trees = [i for i in range(len(shapes)) if len(comps[i]) == 1]
    tset = set(trees)
    is_comb = {i: shapes[i][0] == comb for i in trees}
    A = defaultdict(Counter)
    B = defaultdict(Counter)
    t2t = 0
    for x, y, ty in zip(L["src"].tolist(), L["dst"].tolist(), L["typ"].tolist()):
        if x not in tset:
            continue
        if y in tset and ty != 0:
            t2t += 1
        if ty == 1:
            A[x][em[y]] += 1
        if part[y] == (n - 1, 1):
            B[x][em[y]] += 1
    a_in, b_in_c, b_in_t = Counter(), Counter(), Counter()
    for x in trees:
        for z, c in A[x].items():
            a_in[z] += c
        for z, c in B[x].items():
            b_in_t[z] += c
            if is_comb[x]:
                b_in_c[z] += c
    combs = [i for i in trees if is_comb[i]]
    out = {"tree_to_tree_terms_all_labelled": t2t,
           "A_out_degrees": sorted({sum(A[x].values()) for x in trees}),
           "A_in_degrees": sorted({a_in[x] for x in trees}),
           "B_comb_out": sorted({sum(B[x].values()) for x in combs}),
           "B_comb_out_to_combs": sorted({sum(c for z, c in B[x].items() if is_comb[z])
                                          for x in combs}),
           "B_comb_in_from_combs": sorted({b_in_c[z] for z in combs}),
           "B_comb_in_total": sorted({b_in_t[z] for z in combs})}
    # lumped A and B from the labelled data, with an exact row-lumpability check
    Abar, Bbar, nonlump = {}, {}, 0
    for x in trees:
        s = shapes[x][0]
        a = Counter()
        for z, c in A[x].items():
            a[shapes[z][0]] += c
        b = Counter()
        for z, c in B[x].items():
            b[shapes[z][0]] += c
        if s in Abar:
            nonlump += (Abar[s] != a) + (Bbar[s] != b)
        else:
            Abar[s], Bbar[s] = a, b
    out["nonlump"] = nonlump
    out["Abar"], out["Bbar"] = Abar, Bbar
    # spectral radius of B on the labelled non-comb trees, dense, where small
    nc = [x for x in trees if not is_comb[x]]
    if 0 < len(nc) <= 1000:
        pos = {x: i for i, x in enumerate(nc)}
        Md = np.zeros((len(nc), len(nc)))
        for x in nc:
            for z, c in B[x].items():
                if z in pos:
                    Md[pos[x], pos[z]] += c
        out["rho_labelled_dense"] = float(max(abs(np.linalg.eigvals(Md))))
    elif not nc:
        out["rho_labelled_dense"] = 0.0
    return out


def same_value(field, mine, theirs):
    if field in ("A_out_degrees", "A_in_degrees"):
        a, b = sorted(float(x) for x in mine), sorted(float(x) for x in theirs)
        return len(a) == len(b) and all(abs(x - y) <= 1e-9 * max(1.0, abs(y)) for x, y in zip(a, b))
    if field == "B_closed_classes":
        return {frozenset(c) for c in mine} == {frozenset(c) for c in theirs}
    if field == "B_noncomb_spectral_radius":
        return abs(float(mine) - float(theirs)) <= 1e-6 * max(1.0, abs(float(theirs)))
    if isinstance(theirs, bool) or isinstance(mine, bool):
        return mine is theirs or mine == theirs
    return float(mine) == float(theirs)


def section3(args, store):
    head("[3] results/effective.json")
    with open(os.path.join(RES, "effective.json")) as f:
        ej = json.load(f)
    rng = random.Random(args.seed + 3)
    by_n = {e["n"]: e for e in ej}
    check(sorted(by_n) == list(range(3, NMAX + 1)), "[3] entries for n = 3..14",
          f"found {sorted(by_n)}")
    for n in range(3, NMAX + 1):
        if n not in by_n:
            continue
        t0 = time.time()
        e = by_n[n]
        Abar, Bbar, t2t_by = tree_reps(n, rng)
        mine = eff_from_lumped(n, Abar, Bbar, sum(t2t_by.values()))
        probs = []
        lab_note = ""
        if n <= 7:
            lab = eff_labelled(store["lab"][n])
            # the labelled computation must agree with the shape lumping and with the file
            if lab["nonlump"]:
                probs.append(f"labelled A/B not row-lumpable ({lab['nonlump']})")
            if lab["Abar"] != Abar or lab["Bbar"] != Bbar:
                probs.append("labelled lumped A/B differ from the representative ones")
            exp_lab = sum(orbit_size(n, (s,)) * c for s, c in t2t_by.items())
            if lab["tree_to_tree_terms_all_labelled"] != exp_lab:
                probs.append(f"K-circle tree->tree terms: labelled total "
                             f"{lab['tree_to_tree_terms_all_labelled']}, orbit-weighted "
                             f"representatives {exp_lab}")
            for fld in ("B_comb_out", "B_comb_out_to_combs", "B_comb_in_from_combs",
                        "B_comb_in_total"):
                vals = lab[fld]
                if len(vals) != 1:
                    probs.append(f"{fld} not constant over labelled combs: {vals}")
                elif not same_value(fld, vals[0], e.get(fld)):
                    probs.append(f"{fld}: labelled {vals[0]}, file {e.get(fld)}")
            for fld in ("A_out_degrees", "A_in_degrees"):
                if not same_value(fld, lab[fld], e.get(fld)):
                    probs.append(f"{fld}: labelled {lab[fld]}, file {e.get(fld)}")
            if "rho_labelled_dense" in lab and abs(lab["rho_labelled_dense"] - mine[
                    "B_noncomb_spectral_radius"]) > 1e-6 * max(1.0, mine["B_noncomb_spectral_radius"]):
                probs.append(f"dense labelled rho {lab['rho_labelled_dense']} vs lumped "
                             f"{mine['B_noncomb_spectral_radius']}")
            lab_note = (f"labelled trees: K-circle tree->tree terms "
                        f"{lab['tree_to_tree_terms_all_labelled']}, lumpable")
            if "rho_labelled_dense" in lab:
                lab_note += f", dense labelled rho {lab['rho_labelled_dense']:.6f}"
        lo, hi = mine.pop("_rho_bracket")
        for fld, val in e.items():
            if fld not in mine:
                probs.append(f"field {fld} not recomputed")
                continue
            if not same_value(fld, mine[fld], val):
                probs.append(f"{fld}: mine {mine[fld]}, file {val}")
        if not (lo - 1e-9 <= float(e.get("B_noncomb_spectral_radius", -1)) <= hi + 1e-9
                or (lo == hi == 0.0 and e.get("B_noncomb_spectral_radius") == 0.0)):
            probs.append(f"rho bracket [{lo}, {hi}] misses the file value")
        how = "labelled trees + shape lumping" if n <= 7 else "own shape lumping"
        check(not probs, f"[3] n={n}: all {len(e)} fields ({how})",
              "; ".join(probs) if probs else (lab_note + ("; " if lab_note else "")
                                              + f"rho in [{lo:.9f}, {hi:.9f}], "
                                              f"{time.time() - t0:.1f}s"))
        if n == 7:
            store["lab"].pop(7, None)      # the largest structure; later sections use n <= 6
        gc.collect()


# ----------------------------------------------------------------------------------------
# [4] table.tsv

COLS = ["n", "variant", "cost", "t", "lambda", "tree_mass", "comb_mass", "mass_n-1_1",
        "mass_singletons"]
MASSES = COLS[5:]


def read_table():
    with open(os.path.join(RES, "table.tsv")) as f:
        data = f.read()
    lines = data.split("\n")
    partial = lines[-1]                     # text after the last newline: an unfinished row
    lines = lines[:-1]
    header = lines[0].split("\t") if lines else []
    rows, bad = [], []
    for ln in lines[1:]:
        if not ln.strip():
            continue
        p = ln.split("\t")
        try:
            assert len(p) == len(COLS)
            r = {"n": int(p[0]), "variant": p[1], "cost": p[2], "t_str": p[3], "t": float(p[3])}
            for c, v in zip(COLS[4:], p[4:]):
                r[c] = float(v)
            assert r["variant"] in ("K", "K0") and r["cost"] in (
                "entropy", "component_sm", "component", "coproduct") and 0 < r["t"] <= 1
            rows.append(r)
        except Exception:
            bad.append(ln)
    return header, rows, bad, partial


def entropy(n, sizes):
    return -sum((k / n) * math.log(k / n) for k in sizes)


def weight_exponent(cost, b0, Sh, ty, nchan=None):
    """Section 4 for one term: b0, Sh = components and entropy of the source, ty = move type,
    nchan = |F_S| + |R_S| (the trees in the term's two channels)."""
    if cost == "entropy":
        return Sh
    if cost == "component_sm":
        return (b0 - 1) + (1 if ty == 3 else 0)
    if cost == "component":
        return b0 - 1
    if cost == "coproduct":
        return nchan - 1
    raise ValueError(cost)


def coproduct_lumped_exponent(b0, C, T):
    """Coproduct cost of the lumped terms (one entry per source shape, type T, target
    shape C): (b0(target) - 1) + [EM or SM], the form of section 4 that [1] checks against
    |F_S| + |R_S| - 1 on every labelled term."""
    return b0[C] - 1 + (T >= 2)


def rel_ok(mine, theirs, rel=1e-6, absf=1e-10):
    return abs(mine - theirs) <= rel * max(abs(mine), abs(theirs)) + absf


def compare_row(r, lam, masses):
    errs = []
    if not rel_ok(lam, r["lambda"], 1e-6, 0.0):
        errs.append(f"lambda mine {lam:.12g} file {r['lambda']:.12g}")
    for c in MASSES:
        if not rel_ok(masses[c], r[c]):
            errs.append(f"{c} mine {masses[c]:.10f} file {r[c]:.10f}")
    return errs


def row_name(r):
    return f"(n={r['n']}, {r['variant']}, {r['cost']}, t={r['t_str']})"


def labelled_matrix(L, r):
    n = L["n"]
    src, dst, typ = L["src"], L["dst"], L["typ"]
    b0 = np.array([len(c) for c in L["comps"]], dtype=np.int64)
    sh = np.array([entropy(n, [POP[c] for c in cs]) for cs in L["comps"]])
    keep = typ != 0 if r["variant"] == "K0" else np.ones(len(typ), dtype=bool)
    if r["cost"] == "entropy":
        expo = sh[src]
    elif r["cost"] == "component_sm":
        expo = (b0[src] - 1 + (typ == 3)).astype(float)
    elif r["cost"] == "coproduct":
        expo = L["cop"].astype(float)            # |F_S| + |R_S| - 1 of each term
    else:
        expo = (b0[src] - 1).astype(float)
    w = np.power(r["t"], expo)
    N = len(L["shapes"])
    A = sp.csr_matrix((w[keep], (src[keep], dst[keep])), shape=(N, N))
    return A, keep, b0


def exact_cw_labelled(L, r, keep, b0, v):
    """Exact Collatz-Wielandt bracket for A_t with t rational and integer exponents."""
    t = Fraction(r["t_str"])
    p, q = t.numerator, t.denominator
    src, dst, typ = L["src"][keep], L["dst"][keep], L["typ"][keep]
    if r["cost"] == "coproduct":
        expo = L["cop"][keep].tolist()
    else:
        expo = (b0[src] - 1 + ((typ == 3) if r["cost"] == "component_sm" else 0)).tolist()
    fr = [Fraction(float(x)) for x in v]
    assert all(f > 0 for f in fr)
    E = max(f.denominator for f in fr)
    m = [f.numerator * (E // f.denominator) for f in fr]
    C = max(expo)
    coef = [p ** c * q ** (C - c) for c in range(C + 1)]
    num = [0] * len(m)
    for x, y, c in zip(src.tolist(), dst.tolist(), expo):
        num[x] += coef[c] * m[y]
    den = q ** C
    ratios = [Fraction(num[x], den * m[x]) for x in range(len(m))]
    return min(ratios), max(ratios)


def flags_labelled(L):
    n = L["n"]
    comb = (comb_string(n),)
    sh = L["shapes"]
    return {"tree_mass": np.array([len(s) == 1 for s in sh]),
            "comb_mass": np.array([s == comb for s in sh]),
            "mass_n-1_1": np.array([p == (n - 1, 1) for p in L["part"]]),
            "mass_singletons": np.array([len(s) == n for s in sh])}


def flags_shapes(n, shapes):
    comb = (comb_string(n),)
    return {"tree_mass": np.array([len(s) == 1 for s in shapes]),
            "comb_mass": np.array([s == comb for s in shapes]),
            "mass_n-1_1": np.array([shape_partition(s) == (n - 1, 1) for s in shapes]),
            "mass_singletons": np.array([len(s) == n for s in shapes])}


def coproduct_routes(args, store, n, r, m, rows, cols, logw, b0s, fls, lam, masses, acc):
    """More routes for a coproduct row, on the m-state matrix (rows, cols, logw) of the main
    route (states with b0s components, mass flags fls). Each must give lambda (relative) and
    the masses (absolute) of the main route (lam, masses) to 1e-9:
      similar: the source-charged matrix diag(t^(b0-1)) A_t diag(t^(1-b0)), whose terms cost
               (b0(x) - 1) + [EM or SM]; section 4 states it has the same lambda and law;
      reduced: pf_tree_reduced, for the K rows with t <= 1e-2;
      decimal: pf_decimal on my exact lumped counts, for the K rows with t <= 1e-4 and
               n <= --decimal-nmax.
    Returns a list of problems; acc collects the largest differences and the row counts."""
    if r["cost"] != "coproduct":
        return []
    probs = []

    def compare(name, what, lam2, pi2, fl2, conv2):
        d = max([abs(lam2 - lam) / lam] + [abs(float(pi2[fl2[c]].sum()) - masses[c])
                                           for c in MASSES])
        acc[name] = max(acc[name], d)
        acc["n_" + name] += 1
        if not (conv2 and d <= 1e-9):
            probs.append(f"{row_name(r)}: {what} differs by {d:.1e}"
                         + ("" if conv2 else " (not converged)"))

    lt = math.log(r["t"])
    lam_s, lo_s, hi_s, pi_s, _, _, _, _ = pf_log(m, rows, cols,
                                                 logw + (b0s[rows] - b0s[cols]) * lt, n)
    # its eigenvectors span up to t^77 (n = 12, t = 1e-6, about 1e-462), where the logs carry
    # rounding near 1e-13 and pf_log's own 1e-13 stopping test can miss; a Collatz-Wielandt
    # bracket of 1e-8, as for the main rows, and the agreement are required instead
    compare("similar", "the source-charged similar matrix", lam_s, pi_s, fls,
            hi_s - lo_s <= 1e-8 * lam_s)
    if r["variant"] == "K" and r["t"] <= 1e-2:
        try:
            lam2, eta2, psi2, conv2 = pf_tree_reduced(m, rows, cols, logw, b0s == 1)
            pi2 = psi2 * eta2
            compare("reduced", "the tree-reduced route", lam2, pi2 / pi2.sum(), fls, conv2)
        except (ValueError, ArithmeticError, np.linalg.LinAlgError) as exc:
            probs.append(f"{row_name(r)}: the tree-reduced route failed ({exc})")
    lm = store.get("lumped", {}).get(n)
    if r["variant"] == "K" and r["t"] <= 1e-4 and n <= args.decimal_nmax and lm is not None:
        b0l = np.array([len(s) for s in lm["shapes"]])
        lam3, width, pi3, conv3 = pf_decimal(len(b0l), lm["R"], lm["C"], lm["N"],
                                             coproduct_lumped_exponent(b0l, lm["C"], lm["T"]),
                                             r["t_str"])
        acc["decimal_width"] = max(acc["decimal_width"], width)
        compare("decimal", "the 60-digit Decimal route", lam3, pi3, flags_shapes(n, lm["shapes"]),
                conv3)
    return probs


def cross_note(acc):
    parts = []
    if acc["n_similar"]:
        parts.append(f"the source-charged similar matrix agrees to {acc['similar']:.0e} "
                     f"({acc['n_similar']} rows)")
    if acc["n_reduced"]:
        parts.append(f"the tree-reduced route to {acc['reduced']:.0e} ({acc['n_reduced']} K rows, "
                     f"t <= 1e-2)")
    if acc["n_decimal"]:
        parts.append(f"the 60-digit Decimal route to {acc['decimal']:.0e} ({acc['n_decimal']} K "
                     f"rows, t <= 1e-4; its brackets rel. width <= {acc['decimal_width']:.0e})")
    return "; ".join(parts)


def table_labelled(args, store, n, rs, tag, exact_done):
    """The rows rs at n <= 6, on the labelled A_t (PF pair from the orbit quotient)."""
    t0 = time.time()
    L = store["lab"][n]
    fl = flags_labelled(L)
    shapes = sorted(set(L["shapes"]))
    fls = flags_shapes(n, shapes)
    b0s = np.array([len(s) for s in shapes])
    sidd = {s: i for i, s in enumerate(shapes)}
    sid = np.array([sidd[s] for s in L["shapes"]])
    orbit = np.bincount(sid).astype(float)
    reps = np.array([L["shapes"].index(s) for s in shapes])
    N, m = len(sid), len(shapes)
    P = sp.csr_matrix((np.ones(N), (np.arange(N), sid)), shape=(N, m))
    fails, worst_l, worst_m, worst_cw, worst_lump, worst_dense = [], 0.0, 0.0, 0.0, 0.0, 0.0
    acc = Counter(similar=0.0, reduced=0.0, decimal=0.0, decimal_width=0.0)
    for r in rs:
        A, keep, b0 = labelled_matrix(L, r)
        AP = (A @ P).toarray()
        Abar = AP[reps]
        scale = max(Abar.max(), 1e-300)
        worst_lump = max(worst_lump, float(np.abs(AP - Abar[sid]).max() / scale))
        nz = np.nonzero(Abar)
        lam, _, _, _, conv, _, lx, lp = pf_log(m, nz[0], nz[1], np.log(Abar[nz]), n)
        eta_l = np.exp(lx - lx.max())[sid]
        psi_l = np.exp(lp - lp.max())[sid] / orbit[sid]
        if not (conv and (eta_l > 0).all() and (psi_l > 0).all()):
            fails.append(f"{row_name(r)}: PF solve did not converge to positive vectors")
            continue
        r_lo, r_hi = cw_bounds(A @ eta_l, eta_l)
        l_lo, l_hi = cw_bounds(A.T @ psi_l, psi_l)
        worst_cw = max(worst_cw, (r_hi - r_lo) / lam, (l_hi - l_lo) / lam)
        pi = psi_l * eta_l
        pi /= pi.sum()
        masses = {c: float(pi[fl[c]].sum()) for c in MASSES}
        errs = compare_row(r, lam, masses)
        if not (r_lo * (1 - 1e-6) <= r["lambda"] <= r_hi * (1 + 1e-6)):
            errs.append(f"file lambda outside the bracket [{r_lo}, {r_hi}]")
        if errs:
            fails.append(f"{row_name(r)}: " + "; ".join(errs))
        worst_l = max(worst_l, abs(lam - r["lambda"]) / r["lambda"])
        worst_m = max(worst_m, max(abs(masses[c] - r[c]) for c in MASSES))
        store["recomputed"].append((r, lam, masses))
        if n <= 5:                    # the same solve on the labelled matrix itself
            Ac = A.tocoo()
            lam_d, _, _, pi_d, conv_d, _, _, _ = pf_log(
                N, Ac.row.astype(np.int64), Ac.col.astype(np.int64), np.log(Ac.data), n)
            worst_dense = max(worst_dense, abs(lam_d - lam) / lam,
                              max(abs(float(pi_d[fl[c]].sum()) - masses[c]) for c in MASSES),
                              0.0 if conv_d else np.inf)
        if r["cost"] != "entropy" and r["t"] < 1 and (n <= 5 or args.exact_n6):
            lo, hi = exact_cw_labelled(L, r, keep, b0, eta_l)
            ok = (abs(float(lo) - r["lambda"]) <= 1e-6 * r["lambda"]
                  and abs(float(hi) - r["lambda"]) <= 1e-6 * r["lambda"] and lo <= hi)
            exact_done.append((r, lo, hi, ok))
        fails += coproduct_routes(args, store, n, r, m, nz[0], nz[1], np.log(Abar[nz]), b0s,
                                  fls, lam, masses, acc)
    note = (f"{len(rs)} rows on {N} labelled workspaces; max rel. err lambda {worst_l:.1e}, "
            f"max abs. err masses {worst_m:.1e}; CW brackets rel. width <= {worst_cw:.1e}; "
            f"lumpability of A_t {worst_lump:.0e}")
    if n <= 5:
        note += f"; direct solve on the labelled matrix agrees to {worst_dense:.0e}"
        if worst_dense > 1e-9:
            fails.append(f"orbit-quotient and labelled solves differ by {worst_dense:.1e}")
    xn = cross_note(acc)
    detail = ("; ".join(fails[:4]) + (f" ... {len(fails)} problems" if len(fails) > 4 else "")
              + (f" | {xn}" if xn else "")) if fails else note + (f"; {xn}" if xn else "")
    check(not fails and worst_cw < 1e-8, f"{tag}: lambda and all masses (rel 1e-6, "
          f"+1e-10 abs for printing) from the labelled A_t", detail + f", {time.time() - t0:.1f}s")


def table_lumped(args, store, n, rs, tag):
    """The rows rs at 7 <= n <= 12, on my own lumped matrix."""
    t0 = time.time()
    lm = store["lumped"][n]
    shapes, R, C, T, N = lm["shapes"], lm["R"], lm["C"], lm["T"], lm["N"]
    fl = flags_shapes(n, shapes)
    b0 = np.array([len(s) for s in shapes])
    sh = np.array([entropy(n, [x.count("x") for x in s]) for s in shapes])
    fails, worst_l, worst_m, worst_cw, its_max = [], 0.0, 0.0, 0.0, 0
    acc = Counter(similar=0.0, reduced=0.0, decimal=0.0, decimal_width=0.0)
    for r in rs:
        keep = T != 0 if r["variant"] == "K0" else np.ones(len(T), dtype=bool)
        if r["cost"] == "entropy":
            expo = sh[R]
        elif r["cost"] == "component_sm":
            expo = (b0[R] - 1 + (T == 3)).astype(float)
        elif r["cost"] == "coproduct":
            expo = coproduct_lumped_exponent(b0, C, T).astype(float)
        else:
            expo = (b0[R] - 1).astype(float)
        logw = np.log(N.astype(float)) + expo * math.log(r["t"])
        lam, lo, hi, pi, conv, its, _, _ = pf_log(len(shapes), R[keep], C[keep],
                                                  logw[keep], n)
        its_max = max(its_max, its)
        worst_cw = max(worst_cw, (hi - lo) / lam)
        masses = {c: float(pi[fl[c]].sum()) for c in MASSES}
        errs = compare_row(r, lam, masses)
        if not conv:
            errs.append(f"PF solver did not converge ({its} iterations)")
        if not (lo * (1 - 1e-6) <= r["lambda"] <= hi * (1 + 1e-6)):
            errs.append(f"file lambda outside the bracket [{lo}, {hi}]")
        if errs:
            fails.append(f"{row_name(r)}: " + "; ".join(errs))
        worst_l = max(worst_l, abs(lam - r["lambda"]) / r["lambda"])
        worst_m = max(worst_m, max(abs(masses[c] - r[c]) for c in MASSES))
        store["recomputed"].append((r, lam, masses))
        fails += coproduct_routes(args, store, n, r, len(shapes), R[keep], C[keep], logw[keep],
                                  b0, fl, lam, masses, acc)
    note = (f"{len(rs)} rows; max rel. err lambda {worst_l:.1e}, max abs. err "
            f"masses {worst_m:.1e}; CW bracket rel. width <= {worst_cw:.1e}; at most "
            f"{its_max} inverse iterations")
    xn = cross_note(acc)
    detail = ("; ".join(fails[:4]) + (f" ... {len(fails)} problems" if len(fails) > 4 else "")
              + (f" | {xn}" if xn else "")) if fails else note + (f"; {xn}" if xn else "")
    check(not fails and worst_cw < 1e-8, f"{tag}: lambda and all masses from the checker's own "
          f"lumped matrix ({len(shapes)} shapes, log-domain Noda iteration)",
          detail + f", {time.time() - t0:.1f}s")


def section4(args, store):
    head("[4] results/table.tsv")
    header, rows, bad, partial = read_table()
    keys = Counter((r["n"], r["variant"], r["cost"], r["t"]) for r in rows)
    dups = sum(1 for c in keys.values() if c > 1)
    t1_other = sum(1 for r in rows if r["t"] == 1.0 and r["cost"] != "entropy")
    check(header == COLS and not bad and not dups and not t1_other,
          "[4] header and every complete row parse; no repeated (n, variant, cost, t); at t = 1 "
          "only entropy rows (section 7)",
          f"{len(rows)} rows" + (f", {len(bad)} malformed" if bad else "")
          + (f", {dups} repeated keys" if dups else "")
          + (f", {t1_other} non-entropy rows at t = 1" if t1_other else "")
          + (", an unfinished last line ignored" if partial.strip() else ""))
    grid = {c: {(r["n"], r["variant"], r["t"]) for r in rows if r["cost"] == c}
            for c in ("component_sm", "component", "coproduct")}
    ncop = sum(1 for r in rows if r["cost"] == "coproduct")
    check(ncop > 0 and grid["coproduct"] == grid["component_sm"] == grid["component"],
          "[4] coproduct rows: one for each (n, variant, t) of the component-cost rows",
          f"{ncop} coproduct rows, {len(grid['component_sm'])} component_sm keys; missing "
          f"{len(grid['component_sm'] - grid['coproduct'])}, extra "
          f"{len(grid['coproduct'] - grid['component_sm'])}")
    store["recomputed"] = []
    by_n = defaultdict(list)
    for r in rows:
        by_n[r["n"]].append(r)
    exact_done = {"component": [], "coproduct": []}
    for n in sorted(by_n):
        for fam in ("component", "coproduct"):     # the coproduct rows get lines of their own
            rs = [r for r in by_n[n] if (r["cost"] == "coproduct") == (fam == "coproduct")]
            if not rs:
                continue
            tag = f"[4] n={n}" + (", coproduct cost" if fam == "coproduct" else "")
            if n <= 6:
                table_labelled(args, store, n, rs, tag, exact_done[fam])
            elif n <= min(args.table_nmax, LOG_NMAX) and n in store["lumped"]:
                table_lumped(args, store, n, rs, tag)
            elif n > LOG_NMAX:
                report("SKIP", f"{tag}: {len(rs)} rows not recomputed",
                       f"the dense LU on {len(forest_shapes(n))} shapes would need more than the "
                       f"300 MB budget")
            else:
                report("SKIP", f"{tag}: {len(rs)} rows not recomputed",
                       f"own lumped matrices are built up to n={args.table_nmax} in this run "
                       f"(--table-nmax)")
    for fam, what in (("component", "component costs"), ("coproduct", "coproduct cost")):
        done = exact_done[fam]
        if not done:
            continue
        okall = all(ok for _, _, _, ok in done)
        worst = max(float((hi - lo) / r["lambda"]) for r, lo, hi, _ in done)
        badr = [row_name(r) for r, _, _, ok in done if not ok]
        nn = Counter(r["n"] for r, _, _, _ in done)
        check(okall, "[4] exact rational Collatz-Wielandt brackets on the labelled A_t "
              f"({what}, t < 1): both ends within 1e-6 of the file's lambda",
              (f"{len(done)} rows (" + ", ".join(f"n={k}: {v}" for k, v in sorted(nn.items()))
               + f"); max rel. width {worst:.1e}") if okall else "fails: " + "; ".join(badr[:5]))


# ----------------------------------------------------------------------------------------
# [5] claim (C)

def section5(args, store):
    head("[5] claim (C)")
    for n in range(2, 8):
        nt, tot, bad = store["claimC"][n]                    # counted in section [1]
        check(bad == 0, f"[5] n={n}: no term of K-circle from a tree to a tree, all {nt} "
              f"labelled trees", f"{tot} terms from trees, {bad} tree->tree non-identity")
    if args.no_c8:
        report("SKIP", "[5] n=8 labelled trees", "--no-c8")
    else:
        t0 = time.time()
        n, full = 8, 255
        S8 = np.arange(256, dtype=np.uint8)
        pc8 = PCN[8]
        allin = (S8 == full)[None, :]
        bad = tot = ntr = 0
        buf = []

        def flush(buf):
            C = np.array(buf, dtype=np.uint8)
            inside = ((S8[None, :, None] & C[:, None, :]) == C[:, None, :]).sum(2)
            nF = pc8[None, :] - inside
            isterm = (nF == 1) | (nF == 2)
            ident = (nF == 1) & allin
            return int((isterm & allin & ~ident).sum()), int(isterm.sum())

        for t in labelled_trees_stream(n):
            buf.append(t)
            if len(buf) == 2000:
                b, s = flush(buf)
                bad, tot, ntr = bad + b, tot + s, ntr + len(buf)
                buf = []
        if buf:
            b, s = flush(buf)
            bad, tot, ntr = bad + b, tot + s, ntr + len(buf)
        trees_on.cache_clear()
        # the term count must match the lumped counts (all n=8 shapes, section [1])
        exp_tot = None
        if 8 in store["lumped"]:
            lm = store["lumped"][8]
            per = np.zeros(len(lm["shapes"]), dtype=np.int64)
            np.add.at(per, lm["R"], lm["N"])
            exp_tot = sum(orbit_size(8, s) * int(per[i])
                          for i, s in enumerate(lm["shapes"]) if len(s) == 1)
        ok = bad == 0 and ntr == n_trees(8) and (exp_tot is None or exp_tot == tot)
        check(ok, f"[5] n=8: no term of K-circle from a tree to a tree, all {ntr} labelled "
              f"trees, all 256 subsets", f"{tot} terms from trees"
              + (f" (= lumped count {exp_tot})" if exp_tot is not None else "")
              + f", {bad} tree->tree non-identity, {time.time() - t0:.1f}s")
    rec = [(r, masses) for r, lam, masses in store.get("recomputed", []) if r["variant"] == "K0"]
    worst = max((masses["tree_mass"] for _, masses in rec), default=0.0)
    check(all(m["tree_mass"] <= 0.5 + 1e-12 for _, m in rec),
          "[5] recomputed K0 rows: tree mass <= 1/2", f"{len(rec)} rows, max {worst:.10f}")
    _, rows, _, _ = read_table()
    k0 = [r for r in rows if r["variant"] == "K0"]
    check(all(r["tree_mass"] <= 0.5 + 1e-10 for r in k0),
          "[5] every K0 row of table.tsv reports tree_mass <= 1/2",
          f"{len(k0)} rows, max {max((r['tree_mass'] for r in k0), default=0):.10f}")


# ----------------------------------------------------------------------------------------
# [6] corollary_a.json

COR_COSTS = ("component_sm", "coproduct")
COR_T = (1e-2, 1e-3, 1e-4)
COR_N = tuple(range(3, 11))
COR_PAIRS = ("P_vM_from_trees_ratio", "P_ID_from_trees")
COR_PROBS = ("min_P_EM_from_forests", "P_vM_from_trees_ratio", "max_P_SM_from_trees",
             "P_ID_from_trees")
COR_FIELDS = ("n", "cost", "t", "lambda", "relative_residual") + COR_PROBS


def own_lumped(n, rng):
    """Lumped counts of K from one random labelled representative per forest shape, all 2^n
    subsets S; only used when section [1] did not keep them (a small --table-nmax)."""
    acc = LumpedAcc(sorted(forest_shapes(n)))
    for s in acc.shapes:
        p = list(range(n))
        rng.shuffle(p)
        acc.add(s, shape_counts(n, rep_key(s, p)))
    return acc.done()


def move_probabilities(m, src, dst, typ, logw, leta, lam):
    """P_t(x, m) for every state x (rows) and move type m (columns ID, vM, EM, SM): the sum,
    over the terms x -> y of type m, of w eta(y) / (lam eta(x)), w the weight of the term
    (logw: one entry per term; leta: log eta per state). Each summand is at most the row sum
    of P_t, so nothing overflows; summands far below 1e-300 underflow to 0 harmlessly."""
    a = np.exp(logw + leta[dst] - leta[src] - math.log(lam))
    return np.bincount(src * 4 + typ, weights=a, minlength=4 * m).reshape(m, 4)


def corollary_route(denom, m, src, dst, typ, logw, leta, lam, b0):
    """The fields of one record (section 7) from a PF pair (lam, eta) of A_t on m states with
    b0 components each, and max |row sum of P_t - 1| over all m states. denom: (2n - 2) t
    under the component cost, (2n - 2) t^2 under the coproduct cost."""
    P = move_probabilities(m, src, dst, typ, logw, leta, lam)
    tree, forest = b0 == 1, b0 >= 2
    vm = P[tree, 1] / denom
    f = {"lambda": lam, "min_P_EM_from_forests": float(P[forest, 2].min()),
         "P_vM_from_trees_ratio": [float(vm.min()), float(vm.max())],
         "max_P_SM_from_trees": float(P[tree, 3].max()),
         "P_ID_from_trees": [float(P[tree, 0].min()), float(P[tree, 0].max())]}
    return f, float(np.abs(P.sum(1) - 1).max())


def _num(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return math.nan


def _pair_ok(v):
    return (isinstance(v, list) and len(v) == 2
            and all(isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)
                    for x in v) and v[0] <= v[1])


def corollary_values(f):
    """[(name, value)]: lambda and the six compared probabilities (pairs as [min], [max])."""
    out = [("lambda", _num(f.get("lambda")))]
    for fld in COR_PROBS:
        v = f.get(fld)
        if fld in COR_PAIRS:
            ok = isinstance(v, (list, tuple)) and len(v) == 2
            out += [(fld + "[min]", _num(v[0]) if ok else math.nan),
                    (fld + "[max]", _num(v[1]) if ok else math.nan)]
        else:
            out.append((fld, _num(v)))
    return out


def corollary_diff(a, b):
    """Largest difference between two sets of fields: relative for lambda, absolute else."""
    vb = dict(corollary_values(b))
    return float(np.max([abs(x - vb[k]) / (abs(vb[k]) if k == "lambda" else 1.0)
                         for k, x in corollary_values(a)]))


def corollary_compare(tag, rec, mine):
    """Every value of a record outside the tolerances (lambda rel 1e-6, the rest abs 1e-6) as
    'record field: file value, mine value', and the largest errors (lambda, the rest)."""
    errs, el, ep = [], 0.0, 0.0
    theirs = dict(corollary_values(rec))
    for name, x in corollary_values(mine):
        y = theirs[name]
        if name == "lambda":
            e = abs(x - y) / abs(y) if y else math.inf
            el = max(el, e)
        else:
            e = abs(x - y)
            ep = max(ep, e)
        if not e <= 1e-6:
            errs.append(f"{tag} {name}: file {y!r}, mine {x!r}")
    return errs, el, ep


def section6(args, store):
    head("[6] results/corollary_a.json")
    with open(os.path.join(RES, "corollary_a.json")) as f:
        recs = json.load(f)
    probs, by_key = [], {}
    if not isinstance(recs, list):
        probs.append("the file is not a list of records")
        recs = []
    for r in recs:
        if not isinstance(r, dict):
            probs.append("a record that is not an object")
            continue
        key = (r.get("cost"), r.get("t"), r.get("n"))
        tag = f"({key[0]}, t={key[1]}, n={key[2]})"
        if key in by_key:
            probs.append(f"{tag} repeated")
        by_key[key] = r
        miss = [f for f in COR_FIELDS if f not in r and f != "relative_residual"]
        extra = [f for f in r if f not in COR_FIELDS]
        nopair = [f for f in COR_PAIRS if not _pair_ok(r.get(f))]
        if miss:
            probs.append(f"{tag} lacks {', '.join(miss)}")
        if extra:
            probs.append(f"{tag} has fields not in section 7: {', '.join(extra)}")
        if nopair:
            probs.append(f"{tag} {', '.join(nopair)}: not [min, max] with min <= max")
    want = {(c, t, n) for c in COR_COSTS for t in COR_T for n in COR_N}
    missing = sorted(want - set(by_key))
    other = sorted(set(by_key) - want, key=str)
    if missing:
        probs.append("no record for " + ", ".join(f"({c}, t={t:g}, n={n})" for c, t, n in missing))
    if other:
        probs.append("records outside the grid: " + ", ".join(f"({c}, t={t}, n={n})"
                                                              for c, t, n in other))
    check(not probs, "[6] one record for each cost (component_sm, coproduct), t = 1e-2, 1e-3, "
          "1e-4 and n = 3..10, and no other; the fields of section 7, each pair [min, max] with "
          "min <= max", ("; ".join(probs[:6]) + (f" ... {len(probs)} problems" if len(probs) > 6
                                                  else "")) if probs else f"{len(recs)} records")

    rng = random.Random(args.seed + 6)
    for n in COR_N:
        lm = store.get("lumped", {}).get(n)
        if lm is None:
            lm = own_lumped(n, rng)
        shapes, R, C, T, N = lm["shapes"], lm["R"], lm["C"], lm["T"], lm["N"]
        m = len(shapes)
        b0 = np.array([len(s) for s in shapes])
        L = None
        if n <= 6:                       # every labelled workspace, all its terms (section [1])
            L = store.get("lab", {}).get(n)
            if L is None or not L["all_terms"]:
                L = build_labelled(n, keep_all_terms=True)
            sidd = {s: i for i, s in enumerate(shapes)}
            sid = np.array([sidd[s] for s in L["shapes"]])
            b0l = np.array([len(c) for c in L["comps"]])
            NL = len(sid)
        primary = "labelled" if L is not None else "lumped"
        for cost in COR_COSTS:
            t0 = time.time()
            # the second solver: pf_dense (LAPACK) for the component cost; under the coproduct
            # cost lambda = 1 + O(t^2) sits in a cluster that LAPACK resolves only to about
            # 1e-7 at t = 1e-4, so there the reduction to the trees takes its place
            second = "pf_dense" if cost == "component_sm" else "tree_reduced"
            fails, nrec = [], 0
            worst = dict(lam=0.0, prob=0.0, dev=0.0, cw=0.0, lumped=0.0, direct=0.0)
            worst[second] = 0.0
            for t in COR_T:
                tag = f"({cost}, t={t:g}, n={n})"
                rec = by_key.get((cost, t, n))
                if rec is None:
                    fails.append(f"{tag}: no record in the file")
                    continue
                nrec += 1
                lt = math.log(t)
                # A_t on shapes: N terms of type T from one workspace of shape R to shape C
                if cost == "component_sm":     # weight t^(b0(source) - 1 + [SM])
                    logw = np.log(N.astype(float)) + (b0[R] - 1 + (T == 3)) * lt
                    denom = (2 * n - 2) * t
                else:                          # weight t^((b0(target) - 1) + [EM or SM])
                    logw = np.log(N.astype(float)) + coproduct_lumped_exponent(b0, C, T) * lt
                    denom = (2 * n - 2) * t * t
                lam, lo, hi, _, conv, _, lx, _ = pf_log(m, R, C, logw, n)
                worst["cw"] = max(worst["cw"], (hi - lo) / lam)
                routes = {"lumped": corollary_route(denom, m, R, C, T, logw, lx, lam, b0) + (conv,)}
                try:
                    if second == "pf_dense":   # LAPACK eig on the balanced matrix, power steps
                        Wd = np.zeros((m, m))
                        np.add.at(Wd, (R, C), np.exp(logw))
                        lam2, eta2, _, _, _, _ = pf_dense(Wd)
                        del Wd
                        ok2 = True
                    else:
                        lam2, eta2, _, ok2 = pf_tree_reduced(m, R, C, logw, b0 == 1)
                    ok2 = ok2 and bool((eta2 > 0).all())
                except (ValueError, ArithmeticError, np.linalg.LinAlgError):
                    ok2 = False
                routes[second] = (corollary_route(denom, m, R, C, T, logw, np.log(eta2), lam2, b0)
                                  + (True,)) if ok2 else (None, math.inf, False)
                if L is not None:
                    src, dst, typ = L["src"], L["dst"], L["typ"]
                    if cost == "component_sm":
                        logwl = (b0l[src] - 1 + (typ == 3)) * lt
                    else:                      # each term's own |F_S| + |R_S| - 1
                        logwl = L["cop"] * lt
                    routes["labelled"] = corollary_route(denom, NL, src, dst, typ, logwl, lx[sid],
                                                         lam, b0l) + (conv,)
                    if n <= 5:           # the PF pair of the labelled matrix itself, no lumping
                        lam_d, _, _, _, conv_d, _, lx_d, _ = pf_log(NL, src, dst, logwl, n)
                        routes["direct"] = corollary_route(denom, NL, src, dst, typ, logwl, lx_d,
                                                           lam_d, b0l) + (conv_d,)
                bad = [f"{k} {dev:.1e}" + ("" if cv else ", solver not converged")
                       for k, (_, dev, cv) in routes.items() if not (cv and dev <= 1e-9)]
                worst["dev"] = max([worst["dev"]] + [d for _, d, _ in routes.values()
                                                     if d < math.inf])
                if bad:
                    fails.append(f"{tag}: rows of my P_t do not sum to 1 within 1e-9 ("
                                 + "; ".join(bad) + "); not compared")
                    continue
                mine = routes[primary][0]
                for k, (fk, _, _) in routes.items():
                    if k != primary:
                        d = corollary_diff(fk, mine)
                        worst[k] = max(worst[k], d)
                        if not d <= 1e-9:
                            fails.append(f"{tag}: the {k} route differs from the {primary} route "
                                         f"by {d:.1e}")
                errs, el, ep = corollary_compare(tag, rec, mine)
                fails += errs
                worst["lam"], worst["prob"] = max(worst["lam"], el), max(worst["prob"], ep)
            sname = "pf_dense" if second == "pf_dense" else "the tree-reduced route"
            note = (f"{nrec} records; max rel. err lambda {worst['lam']:.1e}, max abs. err "
                    f"probabilities {worst['prob']:.1e}; rows of P_t sum to 1 within "
                    f"{worst['dev']:.0e}; CW bracket rel. width <= {worst['cw']:.1e}; ")
            if L is not None:
                label = f"over all {NL} labelled workspaces, from their own terms"
                note += (f"same fields from my lumped matrix ({m} shapes) to {worst['lumped']:.0e}, "
                         f"from a second solver ({sname}) to {worst[second]:.0e}")
                if n <= 5:
                    note += f", from a direct solve on the labelled matrix to {worst['direct']:.0e}"
            else:
                label = f"from the checker's own lumped matrix ({m} shapes)"
                note += f"a second solver ({sname}) agrees to {worst[second]:.0e}"
            ratio = "(2n-2) t" if cost == "component_sm" else "(2n-2) t^2"
            check(not fails, f"[6] n={n}, cost {cost}: lambda (rel 1e-6) and the four "
                  f"move-probability fields (abs 1e-6; vM ratio over {ratio}) at t = 1e-2, 1e-3, "
                  f"1e-4, {label}",
                  ("; ".join(fails[:6]) + (f" ... {len(fails)} problems" if len(fails) > 6 else "")
                   if fails else note) + f", {time.time() - t0:.1f}s")
        gc.collect()


# ----------------------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--seed", type=int, default=20261203, help="seed for labellings and samples")
    ap.add_argument("--sample", type=int, default=30,
                    help="shapes sampled per n where not every shape is built "
                         "(n = 13, 14 by default; default 30)")
    ap.add_argument("--table-nmax", type=int, default=12,
                    help="largest n of table.tsv recomputed with own lumped matrices "
                         f"(default 12; at most {LOG_NMAX} within the 300 MB budget)")
    ap.add_argument("--literal-nmax", type=int, default=7,
                    help="largest n of the exhaustive literal-vs-bitmask cross-check (default 7)")
    ap.add_argument("--literal-sample", type=int, default=3,
                    help="shapes per n = 8..14 also built by the literal construction (default 3)")
    ap.add_argument("--exact-n6", type=int, default=1,
                    help="1: exact brackets also for the n = 6 component and coproduct rows "
                         "(default), 0: n <= 5")
    ap.add_argument("--decimal-nmax", type=int, default=8,
                    help="largest n of the 60-digit Decimal route for the K coproduct rows with "
                         "t <= 1e-4 (default 8; 0 = off)")
    ap.add_argument("--no-c8", action="store_true", help="skip the n = 8 labelled check of (C)")
    args = ap.parse_args()

    t_start, c_start = time.time(), time.process_time()
    print(f"verify.py: seed {args.seed}, sample {args.sample}, table-nmax {args.table_nmax}, "
          f"literal-nmax {args.literal_nmax}, literal-sample {args.literal_sample}, "
          f"exact-n6 {args.exact_n6}, decimal-nmax {args.decimal_nmax}, "
          f"n=8 claim (C) {'off' if args.no_c8 else 'on'}", flush=True)
    store = {}
    sections = [("[1]", section1), ("[2]", section2), ("[3]", section3), ("[4]", section4),
                ("[5]", section5), ("[6]", section6)]
    for name, fn in sections:
        try:
            fn(args, store) if fn is not section2 else fn(store)
        except Exception as exc:                                 # report and go on
            import traceback
            traceback.print_exc()
            report("FAIL", f"{name} stopped with an exception", repr(exc))
    nfail = sum(1 for s, _ in STATUS if s == "FAIL")
    npass = sum(1 for s, _ in STATUS if s == "PASS")
    nskip = sum(1 for s, _ in STATUS if s == "SKIP")
    print(f"\nVERDICT: {'ALL CHECKS PASS' if nfail == 0 else 'FAIL'} -- {npass} PASS, {nfail} FAIL, "
          f"{nskip} SKIP; {time.time() - t_start:.0f}s wall, {time.process_time() - c_start:.0f}s CPU")
    sys.exit(0 if nfail == 0 else 1)


if __name__ == "__main__":
    main()
