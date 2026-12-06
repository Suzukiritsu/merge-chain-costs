# The problem: the Merge Markov chain K for any number of leaves, under three families of costs

Definitions, conventions and the statements proved in `proofs/limits.md`. Section and equation numbers refer to:
- [MX26] M. Marcolli, E. Xiao, *Hochschild cocycle and universality of Merge*, arXiv:2611.20305v1 (15 Nov 2026);
- [Xia26] E. Xiao, *A Hopf algebra on nonplanar binary forests*, arXiv:2603.20598v1 (21 Mar 2026);
- [MS25] M. Marcolli, D. Skigin, *Merge on workspaces as Hopf algebra Markov chain*, arXiv:2512.18861v1 (21 Dec 2025);
- [MLH25] M. Marcolli, R. K. Larson, R. Huijbregts, *Extension Condition "violations" and Merge optimality constraints*,
  arXiv:2511.22582 (2025).

## 1. Workspaces

Fix n ≥ 2 and the leaf labels [n] = {1, …, n}. A **tree** is a nonplanar full binary rooted tree whose leaves carry
distinct labels (every internal vertex has exactly two children; a single leaf is a tree). For trees A, B with
disjoint labels, M(A, B) is the tree whose root has children A and B ([MS25] §1.1: M(T, T′) joins two trees to a common
root; nonplanar, so M(A, B) = M(B, A)). A **workspace** (forest) is a set of trees whose label sets partition [n];
b0(F) is its number of trees (components). The state space X_n is the set of all workspaces on [n], **including** the
workspace of n single leaves, written 1ⁿ (in K it is reached by virtual Merge; [MS25] §2 excludes it from the 2025
chain, where it is transient).

Counts: a tree with k labelled leaves can be chosen in (2k − 3)!! ways ((−1)!! = 1), [MS25] (2.13); so
|X_n| = Σ over set partitions {B_1, …, B_r} of [n] of Π_i (2|B_i| − 3)!!; |X_n| = 2, 7, 37, 266, 2431 for n = 2, …, 6.
A tree T is a **comb** (caterpillar) if every internal vertex of T has at least one leaf among its two children;
there are n!/2 combs on [n] for n ≥ 2.

Restriction: for a tree T and a nonempty set U of its leaves, T|_U is the tree obtained by deleting every vertex that
has no descendant leaf in U and then suppressing every vertex left with one child (contracting it with its remaining
child). This is the
deletion quotient of [MS25] §1.1 (T/F_v "the maximal full binary tree obtained by edge contractions") and of [Xia26]
§2 (the map Π_{d,ρ} followed by Φ).

## 2. The coproduct of [Xia26]

[Xia26] Def. 2.1: a binary-admissible cut of T is a set C of edges with (1) no two edges of C on one root-to-leaf path
and (2) no two edges of C with the same parent vertex. [Xia26] Prop. 2.1: the terms of Δ(T) are in bijection with
the subsets S of the leaf set L(T). The paper gives this bijection recursively (proof of Prop. 2.1) and by example;
the explicit form below is derived from that proof and checked against the cuts of Def. 2.1 on every tree with
n ≤ 6 leaves: the term of S is

  Δ_S(T) = F_S(T) ⊗ T|_{L(T)∖S},

where F_S(T) is the forest of the maximal subtrees of T whose leaf sets lie inside S (F_∅ = empty forest, the term
1 ⊗ T; F_{L(T)} = T, the term T ⊗ 1, whose right channel is the empty tree 1). Δ is multiplicative on forests, so for
a workspace F = {T_1, …, T_r} the terms are indexed by S ⊆ [n]:

  F_S = ⋃_i F_{S ∩ L(T_i)}(T_i)   (left channel),   R_S = { T_i|_{L(T_i)∖S} : L(T_i) ⊄ S }   (right channel).

## 3. The chain K of [MX26]

[MX26] (2.2)–(2.5) and (2.8): 𝕂 = Π(1) + B⁺∘Π(2) and 𝒦 = ⊔∘(𝕂 ⊗ id)∘Δ = 𝕂 ⋆ id, where Π(k) projects onto forests with
k components and B⁺ grafts a two-tree forest onto a new root. In this file, in `proofs/limits.md` and in the code the
chain 𝒦 is written K. So, for a workspace F,

  K(F) = Σ_{S ⊆ [n]} [ F_S ⊔ R_S if |F_S| = 1;  M(A, B) ⊔ R_S if F_S = {A, B};  0 otherwise ],

and the matrix of K in the basis X_n is K(F, F′) = the number of subsets S whose term is F′ (terms are counted with
multiplicity). Every term is one of four **moves**:
- **identity** (ID): F_S is one whole component T_i (S = L(T_i)); the result is F itself. There are exactly b0(F)
  identity terms at F;
- **virtual Merge** (vM): F_S is one proper subtree T_v (v a non-root vertex); result T_v ⊔ R_S. ID and vM together
  are the operator K1 of [MX26] (2.4); the label ID is introduced here ([MX26] §5 describes virtual Merge as "depositing an
  accessible term S in the workspace");
- **External Merge** (EM): F_S = {T_i, T_j}, two whole components; result M(T_i, T_j) ⊔ (the other components);
- **Sideward Merge** (SM): F_S = {A, B} with at least one of A, B a proper subtree.
Internal Merge (IM) is not a single move of K; it is vM followed by EM ([MX26] §5: "what is called Internal Merge in
linguistics are the components M_{T_v,T/T_v} ∘ M_{T_v,1} in K ∘ K").

Variants: **K** (all terms; "identity terms kept") and **K°** = K minus its diagonal identity terms ("identity
terms dropped"). K° is a variant introduced here, by analogy with [MS25], which leaves identity maps out of its 2025 chain (§2.2:
IM on a child of the root; §8: SM on a cherry component); an EM + vM chain can only be periodic without identity
terms, as N. Gupta's SURF 2026 abstract reports ("can be periodic"). Apart from the identity terms, K has no diagonal
terms.

## 4. The Hopf algebra Markov chain of a weighted matrix

[MS25] §3.2, (3.5)–(3.8): for a nonnegative irreducible matrix A on X_n with Perron–Frobenius eigenvalue λ and
positive right and left eigenvectors η (Aη = λη) and ψ (ψA = λψ), the chain is
P(x, y) = A(x, y) η(y) / (λ η(x)), and its stationary law is π(x) = ψ(x) η(x) / Σ_z ψ(z) η(z) ([MS25] Prop. 3.1).

**Costs.** For 0 < t ≤ 1, every term (move) from a source workspace x carries a weight t^{c}, and A_t(x, y) is the
sum of the weights of the terms from x to y (identity terms included). Three cost families:
- **entropy cost** ([MS25] Def. 13.1, (13.4)): c = Sh(x) = −Σ_i (k_i/n) ln(k_i/n), where k_1, …, k_r are the leaf
  counts of the components of the source x (Sh = 0 exactly for trees; natural logarithm, as in [MS25] Rem. 13.6,
  μ ∼ e^{n·Sh}). [MS25] uses it on the 2025 chain; applying it to every term of K (identity, vM, EM, SM, and at 1ⁿ,
  where Sh = ln n) is the setting here;
- **coproduct cost** (the grading of [MX26] §2.1 by number of components, applied to the two channels of the
  coproduct term): for the term of S at x,
  c = |F_S| + |R_S| − 1, the number of trees in its left and right channels, minus one. The result y has |R_S| + 1
  components and |F_S| is 2 for EM and SM, 1 for ID and vM, so c = (b0(y) − 1) + 1[the move is EM or SM]: from a
  workspace with b components, ID and EM cost b − 1, vM costs b, SM costs b or b + 1. The −1 multiplies all weights by
  1/t and changes neither the PF eigenvectors nor the chain. Since the cost depends on y only through b0(y), the
  similar matrix diag(t^{b0−1}) A_t diag(t^{1−b0}) charges (b0(x) − 1) + 1[EM or SM] and has the same rescaled chain
  and stationary law;
- **component cost** (for comparison; [MLH25] Def. 7.1 and Prop. 7.2 and [MS25] §11 discuss costs under which
  Sideward Merge is dearer than External and Internal Merge): c = (b0(x) − 1) + 1[the move is SM]; also the
  **component cost without the SM unit**: c = b0(x) − 1.
Remark: a cost that depends only on the source workspace multiplies row x of A by t^{c(x)}; charging the same amount
on the target instead gives the matrix KD instead of DK (D diagonal), which is similar to DK (KD = D⁻¹(DK)D), so the
two have the same PF eigenvalue and the same stationary law π.

**Measured quantities**: λ(t); the tree mass π_t(trees) = Σ_{b0(x)=1} π_t(x); the comb mass; the distribution of
π_t over the tree shapes; for K° the mass on workspaces of shape {n−1, 1} (a tree and one leaf).

## 5. Validation against [MS25] (the 2025 chain)

The 2025 chain G_{n,A} of [MS25] §2 lives on X_n ∖ {1ⁿ}, with moves EM (any two components), IM (for a component T
with at least 3 leaves and a non-root vertex v that is not a child of the root: T ↦ M(T_v, T|_{L(T)∖L(T_v)})), and
minimal SM (two single leaves x, y are cut out and merged into M(x, y), the rest restricted; allowed when x, y are not
both single-leaf components and do not form a cherry component; the two leaves of a cherry inside a larger tree may be
taken, [MS25] §8). In §9.3, an edge F → F′ is counted once per distinct target F′ ([MS25] §2: an edge "whenever there
is a Merge operation" with F′ as result). Targets:
- the matrix K^{P(4),R} of (9.14), rows and columns ordered {2,1,1}, {2,2}, {3,1}, {4}:
  [[4, 1, 2, 0], [4, 0, 0, 1], [3, 3, 2, 1], [0, 3, 0, 4]];
- its PF eigenvalue λ ≈ 6.9656 (proof of Lemma 9.5);
- (9.15): 0.5267, 0.3109, 0.1217, 0.0406, which equal η(℘)ψ(℘)/Λ_{℘,4} for ℘ = {2,1,1}, {2,2}, {3,1}, {4},
  normalised to sum 1 over the four partitions (Λ = 6, 3, 12, 15 the fibre sizes, ψ the left PF vector of (9.14)).
  These are the fibre averages of the stationary law (only condition (9.1) of [MS25] is needed for them); the exact
  last value is 0.04066 (the printed 0.0406 comes from the rounded ψ({4}) = 0.2369), so compare with tolerance 1e-4.
  Counting each operation instead of each distinct target changes row {4} of (9.14) to (0, 6, 0, 4); [MS25] (2.20)
  counts operations (6 SM arrows from a 4-leaf tree), while only distinct targets reproduce (9.14).

## 6. Statements (proved for every n in `proofs/limits.md`, and checked exactly for small n)

- **(A)** With identity terms kept and the coproduct cost, or the component cost with the SM unit, π_t converges as
  t → 0 to the uniform law on the (2n − 3)!! trees, for every n ≥ 2. Corollary A′ (in `proofs/limits.md`): under
  either cost the rescaled chain, as t → 0, leaves a workspace with b ≥ 2 components by External Merge with
  probability 1 − O(t^{b−1}), and leaves a tree almost only by virtual Merge.
- **(B)** With identity terms kept and the entropy cost, π_t converges as t → 0 to the uniform law on the n!/2 combs,
  for every n ≥ 2 (for n ≤ 3 every tree is a comb).
- **(C)** With identity terms dropped (K°) and any positive weights on the moves, π(trees) ≤ ½, for every n ≥ 2.
- Supporting statements found by exact computation, not proved for every n: K is not lumpable onto leaf partitions
  (shown at n = 4: the number of terms from a tree into the fibre of a partition depends on the tree's shape); without
  the SM unit, the component cost gives a t → 0 limit on trees that is not uniform for 4 ≤ n ≤ 12 (for n ≤ 3
  symmetry forces uniformity); with the entropy cost and K°, the t → 0 limit puts mass ½ on combs and ½ on workspaces
  of shape {n−1, 1} for n ≤ 12. Claim (B) differs from [MS25] Thm 13.2,
  where the same entropy cost on the 2025 chain gives the uniform law on all trees.

## 7. Results files (what `verify.py` checks)

Unlabelled shapes are written as canonical strings: a leaf is `x`; a tree with root subtrees A, B is `(` + the two
canonical strings in lexicographic order, concatenated + `)` (so the cherry is `(xx)` and the 3-leaf tree `((xx)x)`);
a forest shape is the list of its trees' strings in lexicographic order. The comb with n leaves has the string
obtained from `x` by repeating s ↦ `(` + sorted(`x`, s) joined + `)` n − 1 times.
- `results/lumped/nNN.json` (n = 2, …, 14): `{"n", "shapes": [forest shapes], "orbit_size": [number of labelled
  workspaces of each shape], "counts": [ {"ID": {j: c}, "vM": {j: c}, "EM": {j: c}, "SM": {j: c}} per shape i ]}`,
  where c is the number of terms of K of that move type from one labelled workspace of shape i to workspaces of
  shape j (keys j are shape indices, as strings). Every labelled workspace of shape i has the same counts.
- `results/table.tsv`: one row per (n, variant, cost, t): `n`, `variant` (`K` or `K0`), `cost` (`entropy`,
  `component_sm`, `component`, `coproduct`), `t`, `lambda` (PF eigenvalue of A_t), `tree_mass`, `comb_mass` (π_t of all combs),
  `mass_n-1_1` (π_t of all workspaces with partition {n−1, 1}), `mass_singletons` (π_t(1ⁿ)). At t = 1 only the
  `entropy` row is written (every cost gives the unweighted chain).
- `results/effective.json`: for n = 3, …, 14, the exact leading-order facts behind the claims: `tree_to_tree_terms_without_identity`
  (number of terms of K° from trees to trees, summed over tree shapes, one representative each), `A_out_degrees` and
  `A_in_degrees` (the sets of out- and in-degrees, over labelled trees, of the matrix "vM from a tree, then EM back",
  i.e. T ↦ M(T_v, T|_{L∖L(T_v)}) over the non-root vertices v), `B_comb_out` (number of terms from one comb into
  workspaces of partition {n−1, 1}, each followed by its EM back to a tree), `B_comb_out_to_combs` (how many of those
  end at a comb), `B_noncomb_spectral_radius` (spectral radius of that leading-order matrix restricted to non-comb
  trees), `B_closed_classes` (closed classes of that matrix on tree shapes), `A_lumped_strongly_connected` (whether
  the "vM, then EM back" matrix, lumped onto tree shapes, is strongly connected), `B_comb_in_from_combs` and
  `B_comb_in_total` (the number of leading-order terms of the entropy-cost matrix arriving at one labelled comb from
  combs, and from all trees). Degrees count terms with multiplicity: the two children of the root each give the tree
  itself back, so the out-degree 2n − 2 includes two terms that return to the same tree.
- `results/corollary_a.json`: one record per (cost, t, n) for the costs `coproduct` and `component_sm`,
  t ∈ {10⁻², 10⁻³, 10⁻⁴} and n = 3, …, 10 (48 records), for the variant K (identity terms kept). Let A_t be the
  weighted matrix on labelled workspaces, λ_t its PF eigenvalue and η_t its right PF eigenvector, and P_t(x, y) = A_t(x, y) η_t(y) / (λ_t η_t(x)) the rescaled chain
  (a stochastic matrix). For a workspace x and a move type m, P_t(x, m) is the sum, over the terms of type m from x
  (one per subset S), of w η_t(y) / (λ_t η_t(x)), where w is the term's weight and y its result; the four values
  P_t(x, ID), P_t(x, vM), P_t(x, EM), P_t(x, SM) sum to 1. Fields: `n`, `cost`, `t`, `lambda` (λ_t),
  `relative_residual` (a numerical diagnostic only),
  `min_P_EM_from_forests` (the minimum of P_t(x, EM) over workspaces x with at least two components),
  `P_vM_from_trees_ratio` (the minimum and the maximum, over trees x, of P_t(x, vM) / ((2n − 2) t²) under the
  coproduct cost and of P_t(x, vM) / ((2n − 2) t) under the component cost),
  `max_P_SM_from_trees` (the maximum of P_t(x, SM) over trees x), `P_ID_from_trees` (the minimum and the maximum of
  P_t(x, ID) over trees x).
- `results/validation.json`: the reproduction of §5 and the n = 4 counts of terms into the partition {3, 1}.
