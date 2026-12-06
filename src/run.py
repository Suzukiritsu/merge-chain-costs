"""Compute everything the README reports. Writes into results/.

  python src/run.py lumped NMAX        exact shape-lumped transition counts of K for n = 2..NMAX
  python src/run.py tables NMAX        PF eigenvalue and masses on a grid of costs and t
  python src/run.py shapes             distribution of the stationary law over tree shapes (selected cases)
  python src/run.py effective NMAX     leading-order chains on trees behind claims (A), (B), (C)
  python src/run.py corollary NMAX     step probabilities of the rescaled chain behind Corollary A' (n = 3..NMAX)
  python src/run.py rate NMAX          entropy cost: mass off the combs at t = 1e-6..1e-30 (80 digits), Prop. B6 (n = 4..NMAX)
  python src/run.py validate           reproduce Marcolli-Skigin (9.14), its eigenvalue and (9.15); lumpability at n = 4

Run on at most two cores: set OMP_NUM_THREADS=2 VECLIB_MAXIMUM_THREADS=2 OPENBLAS_NUM_THREADS=2.
"""
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import chain as C

RES = HERE.parent / "results"
LUMP = RES / "lumped"
T_GRID = [1.0, 0.5, 0.2, 0.1, 0.05, 0.02, 0.01, 1e-3, 1e-4, 1e-6]
FAMILIES = ["entropy", "component_sm", "component", "coproduct"]


def lumped_path(n):
    return LUMP / f"n{n:02d}.json"


def cmd_lumped(nmax):
    LUMP.mkdir(parents=True, exist_ok=True)
    for n in range(2, nmax + 1):
        if lumped_path(n).exists():
            continue
        t0 = time.time()
        shapes, index, counts = C.lumped_counts(n, progress=n >= 12)
        data = {
            "n": n,
            "shapes": [list(s) for s in shapes],
            "orbit_size": [C.orbit_size(s) for s in shapes],
            "counts": [{typ: {str(j): m for j, m in sorted(c[typ].items())} for typ in C.MOVE_TYPES}
                       for c in counts],
        }
        lumped_path(n).write_text(json.dumps(data))
        print(f"n={n}: {len(shapes)} shapes, {time.time() - t0:.1f} s", flush=True)


def load(n):
    d = json.loads(lumped_path(n).read_text())
    shapes = [tuple(s) for s in d["shapes"]]
    counts = [{typ: {int(j): m for j, m in c[typ].items()} for typ in C.MOVE_TYPES} for c in d["counts"]]
    return shapes, d["orbit_size"], counts


def weighted_sparse(shapes, counts, family, t, drop_identity):
    import scipy.sparse as sp

    rows, cols, vals = [], [], []
    for i, s in enumerate(shapes):
        for typ in C.MOVE_TYPES:
            if drop_identity and typ == "ID":
                continue
            for j, m in counts[i][typ].items():
                rows.append(i)
                cols.append(j)
                vals.append(m * t ** C.cost(s, typ, family, shapes[j]))
    N = len(shapes)
    return sp.csr_matrix((vals, (rows, cols)), shape=(N, N))


def perron_tree_reduced(shapes, counts, family, t):
    """PF data of K when the tree block of A_t is the identity (the coproduct cost: from a tree the identity term
    costs 0 and every other term leaves the trees). Then lambda - 1 = rho(Q) with Q = A_tn (lambda - A_nn)^(-1) A_nt,
    which is of order t^2 (Tool T3 with A_tt = I). At t = 1e-6 the eigenvalues of A_t cluster within about
    (2n - 2) t^2 of 1, below what a double-precision eigensolver of A_t resolves, so the tree part is solved from Q
    scaled by 1/t^2, and the rest from eta_n = (lambda - A_nn)^(-1) A_nt eta_t, psi_n = psi_t A_tn (lambda - A_nn)^(-1)."""
    import scipy.linalg as sla
    import scipy.sparse as sp
    import scipy.sparse.linalg as sl

    N = len(shapes)
    W = weighted_sparse(shapes, counts, family, t, False).tocsr()
    tau = np.array([i for i, s in enumerate(shapes) if len(s) == 1])
    nu = np.array([i for i, s in enumerate(shapes) if len(s) != 1])
    A_tt = W[tau][:, tau].toarray()
    if np.abs(A_tt - np.eye(len(tau))).max() != 0.0:
        raise ValueError("tree block is not the identity")
    A_tn = W[tau][:, nu].tocsr()
    A_nt = W[nu][:, tau].toarray()
    A_nn = W[nu][:, nu].tocsc()
    mu = 0.0
    for _ in range(20):
        lu = sl.splu(((1.0 + mu) * sp.identity(len(nu), format="csc") - A_nn).tocsc())
        X = lu.solve(A_nt)
        Qs = (A_tn @ X) / t ** 2
        w, vl, vr = sla.eig(Qs, left=True, right=True)
        k = int(np.argmax(w.real))
        mu_new = float(w[k].real) * t ** 2
        done = abs(mu_new - mu) <= 1e-15 * mu_new
        mu = mu_new
        if done:
            break
    lu = sl.splu(((1.0 + mu) * sp.identity(len(nu), format="csc") - A_nn).tocsc())
    X = lu.solve(A_nt)
    Qs = (A_tn @ X) / t ** 2
    w, vl, vr = sla.eig(Qs, left=True, right=True)
    k = int(np.argmax(w.real))
    eta_t = np.abs(vr[:, k].real)
    psi_t = np.abs(vl[:, k].real)
    eta = np.zeros(N)
    psi = np.zeros(N)
    eta[tau] = eta_t
    eta[nu] = X @ eta_t
    psi[tau] = psi_t
    psi[nu] = lu.solve(np.asarray(A_tn.T @ psi_t).ravel(), trans="T")
    return 1.0 + float(w[k].real) * t ** 2, eta / eta.sum(), psi / psi.sum()


def perron_any(shapes, counts, family, t, drop_identity):
    N = len(shapes)
    if family == "coproduct" and not drop_identity and t < 1e-4:
        return perron_tree_reduced(shapes, counts, family, t)
    if N <= 3000:
        W = C.weighted_matrix(shapes, counts, family, t, drop_identity)
        return C.perron(W)
    import scipy.sparse as sp
    import scipy.sparse.linalg as sl

    W = weighted_sparse(shapes, counts, family, t, drop_identity)
    vals, vecs = sl.eigs(W, k=1, which="LR", tol=1e-13, maxiter=200000)
    lam = float(vals[0].real)
    eta = np.abs(vecs[:, 0].real)
    vals, vecs = sl.eigs(W.T.tocsr(), k=1, which="LR", tol=1e-13, maxiter=200000)
    psi = np.abs(vecs[:, 0].real)
    sigma = lam * (1 + 1e-11) + 1e-300
    lu = sl.splu((sigma * sp.identity(N, format="csc") - W.tocsc()))
    for _ in range(3):
        eta = lu.solve(eta)
        eta /= eta.sum()
        psi = lu.solve(psi, trans="T")
        psi /= psi.sum()
    lam = float((W @ eta).sum() / eta.sum())
    return lam, eta / eta.sum(), psi / psi.sum()


def masses(shapes, pi, n):
    comb = (C.comb_shape(n),)
    out = {"trees": 0.0, "combs": 0.0, "n-1,1": 0.0, "singletons": 0.0}
    for s, p in zip(shapes, pi):
        if len(s) == 1:
            out["trees"] += p
            if s == comb:
                out["combs"] += p
        part = C.shape_partition(s)
        if part == (n - 1, 1):
            out["n-1,1"] += p
        if len(s) == n:
            out["singletons"] += p
    return out


def cmd_tables(nmax, nmin=3):
    RES.mkdir(exist_ok=True)
    path = RES / "table.tsv"
    done = set()
    if path.exists():
        for line in path.read_text().splitlines()[1:]:
            f = line.split("\t")
            done.add((int(f[0]), f[1], f[2], f[3]))
    else:
        path.write_text("n\tvariant\tcost\tt\tlambda\ttree_mass\tcomb_mass\tmass_n-1_1\tmass_singletons\n")
    for n in range(nmin, nmax + 1):
        shapes, sizes, counts = load(n)
        for variant in ("K", "K0"):
            for family in FAMILIES:
                for t in T_GRID:
                    key = (n, variant, family, repr(t))
                    if key in done or (t == 1.0 and family != "entropy"):
                        continue  # at t = 1 every cost gives the unweighted chain
                    t0 = time.time()
                    lam, eta, psi = perron_any(shapes, counts, family, t, variant == "K0")
                    pi = eta * psi
                    pi /= pi.sum()
                    m = masses(shapes, pi, n)
                    with path.open("a") as fh:
                        fh.write(f"{n}\t{variant}\t{family}\t{t!r}\t{lam:.12g}\t{m['trees']:.10f}\t{m['combs']:.10f}"
                                 f"\t{m['n-1,1']:.10f}\t{m['singletons']:.10f}\n")
                    print(f"n={n} {variant} {family} t={t:g}: lam={lam:.6g} trees={m['trees']:.4f} "
                          f"combs={m['combs']:.4f} ({time.time() - t0:.1f} s)", flush=True)


def cmd_shapes(cases):
    out = RES / "tree_shapes"
    out.mkdir(parents=True, exist_ok=True)
    for (n, variant, family, t) in cases:
        shapes, sizes, counts = load(n)
        lam, eta, psi = perron_any(shapes, counts, family, t, variant == "K0")
        pi = eta * psi
        pi /= pi.sum()
        tree_mass = sum(p for s, p in zip(shapes, pi) if len(s) == 1)
        comb = (C.comb_shape(n),)
        per_comb = pi[shapes.index(comb)] / sizes[shapes.index(comb)]
        rows = []
        for i, s in enumerate(shapes):
            if len(s) != 1:
                continue
            rows.append((s[0], sizes[i], pi[i], pi[i] / tree_mass, (pi[i] / sizes[i]) / per_comb))
        rows.sort(key=lambda r: -r[2])
        fn = out / f"n{n:02d}_{variant}_{family}_t{t:g}.tsv"
        with fn.open("w") as fh:
            fh.write("shape\tlabelled_trees\tmass\tshare_of_tree_mass\tper_tree_ratio_to_comb\n")
            for r in rows:
                fh.write(f"{r[0]}\t{r[1]}\t{r[2]:.10f}\t{r[3]:.6f}\t{r[4]:.6f}\n")
        print(f"wrote {fn.name}: tree mass {tree_mass:.4f}", flush=True)


def effective(n):
    """Leading-order chains on tree shapes (exact integer counts), see PROBLEM.md section 6."""
    tshapes = [(s,) for s in C.tree_shapes(n)]
    idx = {s: i for i, s in enumerate(tshapes)}
    size = [C.orbit_size(s) for s in tshapes]
    k = len(tshapes)
    MA = np.zeros((k, k), dtype=np.int64)  # vM from a tree, then EM back (order t under the component cost, t^2 under the coproduct cost)
    MB = np.zeros((k, k), dtype=np.int64)  # into {n-1,1} workspaces, then EM back (entropy cost)
    tree_to_tree_K0 = 0
    for i, s in enumerate(tshapes):
        F = C.representative(s)
        for tgt, typ in C.moves_K(F):
            comps = list(tgt)
            if len(comps) == 1:
                if typ != "ID":
                    tree_to_tree_K0 += 1
                continue
            if len(comps) != 2:
                continue
            back = (C.canon(C.M(comps[0], comps[1])),)
            if typ == "vM":
                MA[i, idx[back]] += 1
            if sorted(C.n_leaves(T) for T in comps) == [1, n - 1]:
                MB[i, idx[back]] += 1
    # in-degree of one labelled tree of shape s': sum_s |s| M(s, s') / |s'|
    def indeg(Mx):
        num = (np.array(size)[:, None] * Mx).sum(axis=0)
        return [num[j] / size[j] for j in range(k)]
    comb = idx[(C.comb_shape(n),)]
    res = {"n": n, "tree_shapes": k, "labelled_trees": int(sum(size)), "tree_to_tree_terms_without_identity": tree_to_tree_K0}
    outA = MA.sum(axis=1)
    inA = indeg(MA)
    res["A_out_degrees"] = sorted(set(int(x) for x in outA))
    res["A_in_degrees"] = sorted(set(round(x, 9) for x in inA))
    # strong connectivity of the lumped A-chain (orbit level)
    res["A_lumped_strongly_connected"] = _strongly_connected(MA)
    outB = MB.sum(axis=1)
    inB_comb = indeg(MB)[comb]
    res["B_comb_out"] = int(outB[comb])
    res["B_comb_out_to_combs"] = int(MB[comb, comb])
    res["B_comb_in_from_combs"] = float(size[comb] * MB[comb, comb] / size[comb])
    res["B_comb_in_total"] = float(inB_comb)
    closed = _closed_classes(MB)
    res["B_closed_classes"] = [[tshapes[j][0] for j in cl] for cl in closed]
    nc = [j for j in range(k) if j != comb]
    if nc:
        sub = MB[np.ix_(nc, nc)].astype(float)
        res["B_noncomb_spectral_radius"] = float(max(abs(np.linalg.eigvals(sub)))) if len(nc) else 0.0
    else:
        res["B_noncomb_spectral_radius"] = 0.0
    return res


def _reach(Mx, start, transpose=False):
    k = Mx.shape[0]
    seen = {start}
    stack = [start]
    while stack:
        u = stack.pop()
        nbrs = np.nonzero(Mx[:, u] if transpose else Mx[u])[0]
        for v in nbrs:
            v = int(v)
            if v not in seen:
                seen.add(v)
                stack.append(v)
    return seen


def _strongly_connected(Mx):
    k = Mx.shape[0]
    return len(_reach(Mx, 0)) == k and len(_reach(Mx, 0, transpose=True)) == k


def _closed_classes(Mx):
    k = Mx.shape[0]
    reach = [_reach(Mx, i) for i in range(k)]
    classes = []
    seen = set()
    for i in range(k):
        if i in seen:
            continue
        cls = {j for j in reach[i] if i in reach[j]}
        seen |= cls
        if all(reach[j] <= cls for j in cls):
            classes.append(sorted(cls))
    return classes


def cmd_effective(nmax):
    out = []
    for n in range(3, nmax + 1):
        t0 = time.time()
        r = effective(n)
        out.append(r)
        print(json.dumps({k: v for k, v in r.items() if k != "B_closed_classes"}), f"({time.time() - t0:.1f} s)",
              flush=True)
    (RES / "effective.json").write_text(json.dumps(out, indent=1))


def corollary(n, t, family="coproduct"):
    """Step probabilities of the rescaled chain P_t(x, y) = A_t(x, y) eta(y) / (lambda eta(x)) (identity terms kept),
    by move type, from workspaces with >= 2 pieces and from trees: the numbers behind Corollary A' in proofs/limits.md.
    Computed on B = D^-1 A_t D with D = diag(t^(b(b-1)/2)), b = number of pieces, which has the same rescaled chain
    and O(1) entries (h is of order t^(b(b-1)/2) on b-piece workspaces), so nothing underflows."""
    shapes, _, counts = load(n)
    N = len(shapes)
    b = np.array([len(s) for s in shapes], dtype=float)
    logd = b * (b - 1) / 2 * math.log(t)
    parts = {typ: np.zeros((N, N)) for typ in C.MOVE_TYPES}
    for i, s in enumerate(shapes):
        for typ in C.MOVE_TYPES:
            for j, m in counts[i][typ].items():
                parts[typ][i, j] += m * t ** C.cost(s, typ, family, shapes[j]) * math.exp(logd[j] - logd[i])
    B = sum(parts.values())
    lam, eta, _ = C.perron(B, polish=8)
    resid = float(np.abs(B @ eta - lam * eta).max() / eta.min())
    prob = {typ: (parts[typ] @ eta) / (lam * eta) for typ in C.MOVE_TYPES}
    total = sum(prob.values())
    assert np.allclose(total, 1.0, atol=1e-9), (n, t, float(total.min()), float(total.max()))
    trees, forests = b == 1, b >= 2
    order = t if family == "component_sm" else t * t  # leading order of P_t(tree, vM): (2n-2) t resp. (2n-2) t^2
    vm_ratio = prob["vM"][trees] / ((2 * n - 2) * order)
    return {
        "n": n, "cost": family, "t": t, "lambda": lam, "relative_residual": resid,
        "min_P_EM_from_forests": float(prob["EM"][forests].min()),
        "P_vM_from_trees_ratio": [float(vm_ratio.min()), float(vm_ratio.max())],
        "max_P_SM_from_trees": float(prob["SM"][trees].max()),
        "P_ID_from_trees": [float(prob["ID"][trees].min()), float(prob["ID"][trees].max())],
    }


def cmd_corollary(nmax):
    out = []
    for family in ("coproduct", "component_sm"):
        for t in (1e-2, 1e-3, 1e-4):
            for n in range(3, nmax + 1):
                r = corollary(n, t, family)
                out.append(r)
                print(json.dumps(r), flush=True)
    (RES / "corollary_a.json").write_text(json.dumps(out, indent=1))


def rate_masses(n, k, shapes, counts):
    """Tree and comb masses of the stationary law of K under the entropy cost at t = 10^-k (mpmath arithmetic)."""
    import mpmath as mp

    t = mp.mpf(10) ** -k
    N = len(shapes)
    W = mp.matrix(N, N)
    for i, s in enumerate(shapes):
        for typ in C.MOVE_TYPES:
            w = t ** mp.mpf(C.cost(s, typ, "entropy"))
            for j, m in counts[i][typ].items():
                W[i, j] += m * w
    # rough PF eigenvalue by power iteration, then inverse iteration just above it for both PF vectors
    x = mp.matrix([1] * N)
    for _ in range(180):
        x = W * x
        x = x / sum(x)
    lam = sum(W * x) / sum(x)
    M = lam * (1 + mp.mpf(10) ** -40) * mp.eye(N) - W
    eta, psi = mp.matrix([1] * N), mp.matrix([1] * N)
    for _ in range(12):
        eta = mp.lu_solve(M, eta)
        eta /= sum(eta)
        psi = mp.lu_solve(M.T, psi)
        psi /= sum(psi)
    pi = [eta[i] * psi[i] for i in range(N)]
    tot = sum(pi)
    comb = (C.comb_shape(n),)
    trees = sum(p for s, p in zip(shapes, pi) if len(s) == 1) / tot
    combs = sum(p for s, p in zip(shapes, pi) if tuple(s) == comb) / tot
    return trees, combs


def cmd_rate(nmax):
    import mpmath as mp

    mp.mp.dps = 80
    out = []
    H = lambda p: -sum(x * math.log(x) for x in p if x > 0)
    for n in range(4, nmax + 1):
        shapes, _, counts = load(n)
        h1, h2 = H([(n - 1) / n, 1 / n]), H([(n - 2) / n, 2 / n])
        ks = (6, 10, 15, 20, 30)
        masses = {k: rate_masses(n, k, shapes, counts) for k in ks}
        noncomb = {k: masses[k][0] - masses[k][1] for k in ks}
        slopes = {f"{a}..{b}": float(mp.log(noncomb[a] / noncomb[b]) / ((b - a) * mp.log(10)))
                  for a, b in zip(ks, ks[1:])}
        r = {"n": n, "h2_minus_h1": h2 - h1, "slope_log_noncomb_tree_mass_vs_log_t": slopes,
             "noncomb_tree_mass": {f"1e-{k}": float(noncomb[k]) for k in ks},
             "nontree_mass": {f"1e-{k}": float(1 - masses[k][0]) for k in ks}}
        out.append(r)
        print(json.dumps(r), flush=True)
    (RES / "rate_b6.json").write_text(json.dumps(out, indent=1))


def cmd_validate():
    import ms25

    order, R, ok, sizes, A, forests = ms25.reduced_matrix(4, distinct_targets=True)
    want = [(2, 1, 1), (2, 2), (3, 1), (4,)]
    perm = [order.index(p) for p in want]
    R = R[np.ix_(perm, perm)]
    target = np.array([[4, 1, 2, 0], [4, 0, 0, 1], [3, 3, 2, 1], [0, 3, 0, 4]])
    lam, eta, psi = C.perron(R, polish=0)
    c = np.array([sizes[p] for p in want])
    per = eta * psi / c
    per /= per.sum()
    fibre = eta * psi / (eta * psi).sum()
    # same chain counted with multiplicity
    _, Rm, okm, _, _, _ = ms25.reduced_matrix(4, distinct_targets=False)
    lam_m = C.perron(Rm, polish=0)[0]
    # K is not lumpable onto partitions at n = 4: terms from a balanced tree and from a comb into the fibre {3,1}
    bal = frozenset((frozenset((0, 1)), frozenset((2, 3))))
    comb = frozenset((frozenset((frozenset((0, 1)), 2)), 3))
    into31 = {}
    for name, T in (("balanced", bal), ("comb", comb)):
        into31[name] = sum(1 for tgt, typ in C.moves_K(frozenset((T,)))
                           if C.shape_partition(C.forest_shape(tgt)) == (3, 1))
    res = {
        "ms25_9_14_reproduced": bool((R == target).all()),
        "ms25_rows_constant_on_fibres": bool(ok),
        "ms25_lambda": lam,
        "ms25_9_15_per_forest_normalised_over_partitions": [round(x, 4) for x in per],
        "ms25_fibre_masses": [round(x, 4) for x in fibre],
        "ms25_lambda_with_multiplicity": lam_m,
        "K_terms_into_partition_3_1_from_balanced_and_comb": into31,
    }
    (RES / "validation.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "lumped":
        cmd_lumped(int(sys.argv[2]))
    elif cmd == "tables":
        cmd_tables(int(sys.argv[2]), int(sys.argv[3]) if len(sys.argv) > 3 else 3)
    elif cmd == "shapes":
        cases = [(n, v, f, t) for n in (6, 8, 10) for v in ("K",) for f in ("entropy", "component_sm", "component", "coproduct")
                 for t in (0.01, 1e-4)]
        cmd_shapes(cases)
    elif cmd == "effective":
        cmd_effective(int(sys.argv[2]))
    elif cmd == "corollary":
        cmd_corollary(int(sys.argv[2]))
    elif cmd == "rate":
        cmd_rate(int(sys.argv[2]))
    elif cmd == "validate":
        cmd_validate()
    else:
        raise SystemExit(__doc__)
