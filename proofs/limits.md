# Proofs of claims (A), (B), (C)

Notation as in PROBLEM.md. X = X_n, the workspaces on n labelled leaves; τ ⊂ X the trees, ν = X ∖ τ the rest.
For a tree T, L(T) is its leaf set, T_v the subtree below a vertex v, T∖U = T|_{L(T)∖U} the restriction to the
other leaves, and M(A, B) the tree with root children A, B. A_t is the weighted matrix of PROBLEM.md §4.

## 0. Facts used throughout

**F1 (K and K° are irreducible).** From any workspace, virtual Merge of single leaves (T ↦ ℓ ⊔ T∖{ℓ}) reaches the
all-singletons workspace 1ⁿ; from 1ⁿ, External Merges following the structure of any target forest reach it. So the
move graph is strongly connected, with or without identity terms, and A_t is irreducible for every t > 0. Hence A_t
has a simple PF eigenvalue λ(t) with positive eigenvectors, and π_t = ψη is its unique stationary law.

**F2 (from a tree, every non-identity move gives exactly two components).** Let T be a tree. A vM term gives
T_v ⊔ T∖L(T_v) with both parts non-empty (v is not the root). An SM term has S = L(A) ∪ L(B) with A, B disjoint
subtrees that are not siblings; if S were all of L(T), then (as the root's two children c₁, c₂ split L(T)) A and B
would lie under different children and cover them, so A = T_{c₁}, B = T_{c₂}, which are siblings; so T∖S is
non-empty and the result has two components. EM needs two components, so it cannot act on a tree. Hence the only
term of K from a tree to a tree is its single identity term, and K° has no tree-to-tree term at all. More generally,
only EM lowers b0: ID keeps it, vM raises it by one, and in an SM at least one of A, B is a proper subtree, whose
component leaves a non-empty remainder in R_S, so b0 does not drop.

**F3 (the restriction of a weighted chain to trees).** Write A_t in blocks over (τ, ν). If λ > ρ(A_νν), the PF
equations Aη = λη and ψA = λψ are equivalent to

  (λ − A_ττ) η_τ = S(λ) η_τ,   ψ_τ (λ − A_ττ) = ψ_τ S(λ),   with S(λ) = A_τν (λ − A_νν)⁻¹ A_ντ,
  η_ν = (λ − A_νν)⁻¹ A_ντ η_τ,   ψ_ν = ψ_τ A_τν (λ − A_νν)⁻¹,

and then π(ν) / π(τ) = ψ_τ A_τν (λ − A_νν)⁻² A_ντ η_τ / (ψ_τ η_τ).

**F4 (continuity of a simple PF eigenvalue).** If nonnegative matrices B(t) → B as t → 0, and the spectral radius
ρ(B) is an algebraically simple eigenvalue of B with right and left eigenvectors η_B, ψ_B (nonnegative, normalised
to sum 1), then ρ(B(t)) → ρ(B), and the normalised nonnegative eigenvectors of B(t) for ρ(B(t)) converge to η_B and
ψ_B (eigenprojections of simple eigenvalues depend continuously on the matrix; for small t, ρ(B(t)) is the only
eigenvalue near ρ(B), so it is simple too).

**F5 (how F4 is used).** In both proofs below, A_t tends to the block-triangular matrix [[I, *], [0, 0]], whose
spectral radius is 1; the spectral radius is continuous, so λ(t) → 1. (Alternatively: S(λ) ≤ S(1) entrywise for
λ ≥ 1, so λ(t) − 1 ≤ ρ(S(1)) → 0.) Then B(t) := S(λ(t))/ε(t), with ε(t) the order of S, is a family of nonnegative
matrices with a limit, and by F3 the positive vectors η_τ, ψ_τ are its right and left eigenvectors for
(λ(t) − 1)/ε(t); a positive eigenvector of a nonnegative matrix belongs to its spectral radius, so
(λ(t) − 1)/ε(t) = ρ(B(t)), and F4 applies.

## 1. Claim (C): without identity terms, at most half of the mass is on trees

Let P be any Markov chain on X whose moves are moves of K° (any positive weights, in particular the chain of A_t for
any cost). By F2, P(x, τ) = 0 for x ∈ τ. If π is stationary,
  π(τ) = Σ_y π(y) P(y, τ) = Σ_{y ∈ ν} π(y) P(y, τ) ≤ Σ_{y ∈ ν} π(y) = 1 − π(τ),
so π(τ) ≤ ½. ∎

## 2. Claim (A): costs that count components

Two costs are treated together.
- The **coproduct cost** weights the term of S at x by t^{|F_S| + |R_S| − 1}. Here |F_S| + |R_S| is the number of
  trees in the two channels of the coproduct term F_S ⊗ R_S, that is, its degree in the grading of [MX26] §2.1 by
  number of components. The −1 multiplies every weight by 1/t, which changes neither η, ψ nor the chain. The result y
  of the term has |R_S| + 1 components, so the cost is b0(y) − 1 + 1[EM or SM]: from a workspace with b components,
  ID and EM cost b − 1, vM costs b, and SM costs b (if one of the two merged trees is a whole component) or b + 1.
- The **component cost with the SM unit** is (b0(x) − 1) + 1[SM], with x the source.

Write ε = t² for the coproduct cost and ε = t for the component cost. Blocks (τ = trees, ν = the rest):
- A_ττ = I (F2: the identity term is the only tree-to-tree term, and under both costs it costs 0);
- A_τν = (ε/t)(V + t S₃), where V counts the vM terms from trees and S₃ the SM terms from trees (from a tree, a vM
  costs 1 and an SM 2 under the coproduct cost, 0 and 1 under the component cost);
- A_ντ = t E, where E counts EM terms from two-component workspaces to trees (only EM lowers b0, by one, so only
  two-component workspaces reach trees in one step, and such an EM costs 1 under both costs);
- A_νν has every entry O(t) (under both costs every term from a workspace with b0 ≥ 2 costs at least b0 − 1 ≥ 1).

**Lemma A1.** For a tree T and a non-root vertex v, the vM term T_v ⊔ T∖L(T_v) is followed by exactly one EM term
back to a tree, giving M(T_v, T∖L(T_v)). If v is a child of the root this is T itself; otherwise it is the Internal
Merge of T_v ([MS25] §2.2). So V E = 2I + Λ, where Λ(T, T′) counts the vertices v at depth ≥ 2 with
M(T_v, T∖L(T_v)) = T′.

**Lemma A2 (counting; for the Internal Merge moves this is [MS25] Prop. 2.3).** Every row and every column of V E sums to 2n − 2.
*Rows*: a tree with n leaves has 2n − 1 vertices, so 2n − 2 non-root vertices.
*Columns*: fix T′ = M(P, Q) with p and q leaves. A pair (T, v) gives T′ exactly when {T_v, T∖L(T_v)} = {P, Q}. If
T_v = P, then T is obtained from Q by attaching P on one of the 2q − 1 places of Q: one of its 2q − 2 edges (subdivide
the edge and hang P from the new vertex), or above its root (then T = T′ and v is a child of the root). Different
places give different T (they differ in where the parent of P sits in Q), and v is determined by T and P. So T_v = P
gives 2q − 1 pairs, T_v = Q gives 2p − 1, and the total is 2(p + q) − 2 = 2n − 2. ∎

**Lemma A3.** V E is irreducible on τ. Its digraph has equal in- and out-degree at every vertex (A2), so it is strongly
connected as soon as it is weakly connected (the Eulerian argument of [MS25] Prop. 5.4). It is weakly connected:
moving a leaf ℓ at depth ≥ 2 to the root is an Internal Merge, repeated such moves turn any tree into a comb ([MS25] Prop. 5.2), and any comb can be turned into any other (same reference).

**Proof of (A).** For small t, ρ(A_νν) = O(t) < 1 ≤ λ(t) (A_t ≥ the identity block on τ), and λ(t) → 1 by F5. By F3
with A_ττ = I,
  (λ − 1) η_τ = S(λ) η_τ,  S(λ) = ε (V + t S₃)(λ − A_νν)⁻¹ E,
and entrywise V E / λ ≤ S(λ)/ε ≤ V E / λ + O(t), because (λ − A_νν)⁻¹ = λ⁻¹ I + O(t) is entrywise at least λ⁻¹ I. By
A2–A3, V E has constant row sums 2n − 2, so ρ(S(λ)/ε) = (2n − 2)/λ + O(t), and λ(t) = 1 + (2n − 2) ε + O(εt). The PF
eigenvalue 2n − 2 of V E is simple with constant right and left eigenvectors (A2, A3), so by F4–F5 η_τ(t) and ψ_τ(t)
tend to constants on τ. For the mass off the trees, write W = (λ − A_νν)⁻¹; then W² = λ⁻¹ W + λ⁻¹ W A_νν W, and
F3 gives π(ν)/π(τ) = ψ_τ A_τν W² A_ντ η_τ / ψ_τ η_τ = λ⁻¹ ψ_τ S(λ) η_τ / ψ_τ η_τ + O(εt) = (λ − 1)/λ + O(εt). Hence
π_t tends to the uniform law on the (2n − 3)!! trees, and the tree mass is 1 − (2n − 2) ε + O(εt): 1 − (2n − 2)t² + O(t³)
under the coproduct cost, 1 − (2n − 2)t + O(t²) under the component cost. ∎

*Without the SM unit.* Under the plain component cost b0(x) − 1, a Sideward Merge from a tree costs 0, like a virtual
Merge, so S(λ)/t → (V + S₃)E/λ, and the limit on trees is given by the PF vectors of (V + S₃)E. In the computations
it is not uniform for 4 ≤ n ≤ 12 (`results/table.tsv`, cost `component`; computed, not proved). Under the coproduct
cost, from a tree, a Sideward Merge term has three trees in its two channels and a virtual Merge term two, so it costs
one more. Since the coproduct weight depends on the result y only through b0(y), A_t = M_t D with D = diag(t^{b0 − 1});
the similar matrix D M_t charges b0(x) − 1 at the source plus one unit per grafting B⁺ (EM or SM), with the same
rescaled chain and the same stationary law.

**Corollary A′ (External Merge forms, Internal Merge transforms).** Under either cost, let P_t be the rescaled chain
p(x, y) = A_t(x, y) h(y) / (λ h(x)). As t → 0: (i) from every workspace with b ≥ 2 pieces, the step taken is External
Merge with probability 1 − O(t^{b−1}); (ii) from a tree, the chain stays with probability 1 − (2n − 2)ε + O(εt), leaves
by virtual Merge with probability (2n − 2)ε + O(εt), and by Sideward Merge with probability O(εt). So at strong cost the
dynamics forms structure by External Merge and changes a tree only by virtual Merge followed by External Merge back,
that is, by Internal Merge.

*Proof.* Order the workspaces by their number b of pieces, normalise h ≍ 1 on trees (by (A)), and write A_{≥b} for
the block on workspaces with at least b pieces: its entries are O(t^{b−1}) (under both costs a term from a workspace
with b′ pieces costs at least b′ − 1), so for b ≥ 2 its spectral radius is O(t^{b−1}) < λ, and h restricted to it is
(λ − A_{≥b})⁻¹ applied to the External Merge terms into b − 1 pieces (the only steps that lower b, F2). An External
Merge from b pieces costs b − 1 under both costs. Expanding the inverse, h(x) = λ⁻¹ Σ_{EM} t^{b−1} h(y) (1 + O(t^{b−1})),
and every workspace with b ≥ 2 pieces has C(b, 2) ≥ 1 External Merge terms; by induction on b, h(x) ≍ t^{b(b−1)/2}.
Hence from x with b ≥ 2 pieces the External Merge terms carry total probability λ⁻¹ Σ_{EM} t^{b−1} h(y)/h(x) =
1 − O(t^{b−1}), while the identity terms carry b t^{b−1}/λ, virtual Merge terms (cost at least b − 1, into b + 1
pieces) O(t^{b−1} · t^{b}) and Sideward Merge terms (cost at least b, into b or b + 1 pieces) O(t^{b}). From a tree, the
identity term carries 1/λ = 1 − (2n − 2)ε + O(εt) ((A)); each Sideward Merge term has weight ε and leads to a two-piece
workspace y with h(y) = O(t), so it carries O(εt); no External Merge acts on a tree; so virtual Merge carries the
rest, (2n − 2)ε + O(εt). ∎

*Check (exact lumped chains, n = 3, …, 10; `src/run.py corollary 10` → `results/corollary_a.json`).* Under the
coproduct cost, the smallest External Merge probability over workspaces with at least two pieces is 0.998 at
t = 10⁻³ (0.978 at t = 10⁻², 0.9998 at t = 10⁻⁴); from trees, virtual Merge has probability between (2n − 2)t² and
1.004(2n − 2)t² at t = 10⁻³, and Sideward Merge at most 1.2 × 10⁻⁷. Under the component cost the same minimum is
0.998 at t = 10⁻³ (0.981 at t = 10⁻², 0.9998 at t = 10⁻⁴); from trees, virtual Merge has probability between
0.96(2n − 2)t and (2n − 2)t at t = 10⁻³, and Sideward Merge at most 1.1 × 10⁻⁴.

## 3. Claim (B): the entropy cost

The weight of a term from x is t^{Sh(x)}, with Sh(tree) = 0. Write h₁ = Sh(n−1, 1).

**Lemma B1 (cheapest non-tree).** If x has at least two components, Sh(x) ≥ h₁, with equality only for the
partition {n−1, 1}. Merging two blocks of a partition lowers its entropy by (a + b)/n · H(a/(a+b), b/(a+b)) > 0
(the grouping identity, [MS25] Prop. 13.8), so a partition with r ≥ 3 blocks has larger entropy than some two-block
partition {k, n−k}; and k ↦ Sh(k, n−k) = H(k/n) is strictly increasing on 1 ≤ k ≤ n/2, so the minimum over two-block
partitions is at k = 1 only.

Blocks: A_ττ = I; A_τν = V + S₃ (from a tree every term has weight t⁰ = 1); A_ντ = EM terms weighted t^{Sh(x)}; all
entries of A_νν are O(t^{h₁}). Let P₁ be the set of workspaces of shape {n−1, 1} (a tree and one leaf); let
h₂ = Sh(n−2, 2) > h₁ (B1), the next cost of a two-component workspace. Then
  S(λ) = t^{h₁} ( (V + S₃)|_{τ→P₁} E|_{P₁→τ} / λ + O(t^{min(h₁, h₂ − h₁)}) ),
and the leading matrix is M_B := (V + S₃)|_{τ→P₁} E|_{P₁→τ}.

**Lemma B2 (what M_B does).** From a tree T, the terms landing in P₁ are: vM of a leaf ℓ (giving ℓ ⊔ T∖{ℓ}); vM of a
subtree with n − 1 leaves (it exists when the root has a leaf child ℓ, and gives ℓ ⊔ T∖{ℓ} again); and SM with
S = L(A) ∪ L(B), |S| = n − 1 (giving M(A, B) ⊔ ℓ, and M(A, B) = T∖{ℓ}). EM from ℓ ⊔ R goes back to M(ℓ, R). So M_B
moves one leaf ℓ to the root: T ↦ M(ℓ, T∖{ℓ}), with multiplicity m(T, ℓ) = 1 + [depth(ℓ) ≤ 2]. Reason: the maximal
subtrees inside L∖{ℓ} are the siblings of the vertices on the path from ℓ up to (not including) the root, so there are
depth(ℓ) of them; L∖{ℓ} is a single subtree exactly when depth(ℓ) = 1 (the extra vM term), and the union of two
non-sibling subtrees exactly when depth(ℓ) = 2 (the extra SM term). The identity M(A, B) = T∖{ℓ} in the SM case holds because T∖{ℓ} is a
tree on L(A) ∪ L(B) in which A and B are both subtrees, so its root's children are A and B.

**Lemma B3 (combs; the leaf moves of [MS25] Prop. 5.2).** (a) If T is a comb, M(ℓ, T∖{ℓ}) is a comb. (b) From any tree, moving each
leaf once to the root, in any order, gives a comb. (c) Any comb on L can be turned into any other by such moves.
So the combs form the only closed class of M_B, and every tree reaches it.

**Lemma B4 (counts on combs, n ≥ 4).** Let T = M(x₁, M(x₂, … M(x_{n−1}, x_n) …)) be a comb. By B2, m(T, ℓ) = 2 for
the leaves at depth 1 and 2, which for n ≥ 4 are exactly x₁ and x₂, and m(T, ℓ) = 1 for the others. So each comb has n + 2 terms, all to combs. Each comb T′ also receives n + 2 from combs:
T′ = M(ℓ, R) arises from the n combs obtained by inserting ℓ into R at a place that keeps a comb (above the root, on
one of the n − 3 spine edges, or on one of the two edges to the bottom leaves), plus one more term from T′ itself
(the vM of R) and one from the comb in which the top two leaves of T′ are swapped (its SM term). So the block of M_B on combs
has every row and column sum n + 2. (The n − 3 non-combs with T − ℓ = R add n − 2 more, so T′ receives 2n in all.)

**Lemma B5 (the rest is smaller).** Write a non-comb tree as a spine of leaves x₁, …, x_k (k ≥ 0) above a core C
whose root has no leaf child (|C| ≥ 4, so k ≤ n − 4): T = M(x₁, M(x₂, … M(x_k, C) …)). A move of a core leaf ℓ gives
M(ℓ, x₁, …, x_k, C∖{ℓ}) (spine notation), whose core, if any, lies inside C∖{ℓ}: a strictly smaller core, or no core
(a comb). A move of a spine leaf keeps C and permutes the spine. Ordering the non-comb trees by core size makes M_B
block-triangular, and in each diagonal block (fixed C) the row sums are, by the depth rule of B2 (spine leaves have
depth 1, 2, …, k; core leaves have depth ≥ k + 2 and leave the block), k + 2 (k ≥ 2), k + 1 (k = 1) or 0 (k = 0). So
the non-comb part of M_B has spectral radius at most n − 2 < n + 2 (attained from n = 6).

**Proof of (B).** For n ≤ 3 every tree is a comb and the claim follows as in (A) from symmetry. Let n ≥ 4; λ(t) → 1
by F5. By B3–B5,
the PF eigenvalue of M_B is n + 2, attained only on the closed class of combs, so it is simple; its left eigenvector
is supported on combs and constant there (B4), its right eigenvector is positive and constant on combs. As in (A),
λ(t) − 1 = t^{h₁}(n + 2 + o(1)), S(λ(t))/t^{h₁} → M_B, and F4 gives ψ_τ → uniform on combs (zero on other trees),
η_τ → a positive vector, constant on combs. With F3, π(ν)/π(τ) = O(t^{h₁}) → 0. So π_t tends to the uniform law on
the n!/2 combs. ∎

**Proposition B6 (the rate).** Let n ≥ 4 and h₂ = Sh(n−2, 2). Under the entropy cost there are constants
0 < c ≤ C such that, for all small t,
  c t^{h₂ − h₁} ≤ 1 − π_t(combs) ≤ C t^{h₂ − h₁},
and the mass off the trees is only O(t^{h₁}) = o(t^{h₂ − h₁}). So the non-comb trees lose their mass only like
t^{h₂ − h₁}; h₂ − h₁ = 0.131, 0.173, 0.186, 0.188 for n = 4, 5, 6, 7, and h₂ − h₁ ~ (ln n)/n as n → ∞.

*Proof.* Write H(p) = −p ln p − (1 − p) ln(1 − p), so that Sh(n−k, k) = H(k/n), and let P₂ be the set of workspaces of
shape {n−2, 2}.

Step 0 (the order of the costs). (a) Every workspace outside τ ∪ P₁ ∪ P₂ has Sh > h₂. A two-component one has shape
{n−k, k} with 3 ≤ k ≤ n/2, and H(k/n) > H(2/n) (B1). One with r ≥ 3 components can be split into two groups of
components with at least two leaves each (the largest component against the rest if the largest has at least two
leaves; otherwise all components are single leaves, and two of them go against the other n − 2 ≥ 2). Grouping
strictly lowers the entropy (B1), so Sh > H(k/n) ≥ h₂ for the sizes k, n − k of the two groups. (b) h₂ < 2h₁. H is
strictly concave with H(0) = 0, so for 0 < x < y ≤ 1, H(x) > (x/y) H(y) + (1 − x/y) H(0) = (x/y) H(y); with x = 1/n,
y = 2/n this is 2H(1/n) > H(2/n).

Step 1 (expansion of S). For small t, every entry of A_νν is O(t^{h₁}) and λ(t) → 1 (F5), so
W = (λ − A_νν)⁻¹ = Σ_{j ≥ 0} λ^{−j−1} A_νν^j. Hence S(λ) = A_τν W A_ντ is a sum over paths T → x₀ → x₁ → … → x_j → T′
with T, T′ trees and x₀, …, x_j ∈ ν, and the path carries t^{Sh(x₀) + … + Sh(x_j)} λ^{−j−1} times its multiplicity
(the first step leaves a tree and costs t⁰). The paths with j = 0 and x₀ ∈ P₁ give λ⁻¹ t^{h₁} M_B; those with j = 0 and
x₀ ∈ P₂ give λ⁻¹ t^{h₂} M₂, with M₂ := (V + S₃)|_{τ→P₂} E|_{P₂→τ}; every other path has exponent at least
min(2h₁, min Sh outside τ ∪ P₁ ∪ P₂), which exceeds h₂ by Step 0. With B(t) := S(λ(t))/t^{h₁} and
δ := h₂ − h₁,
  B(t) = λ⁻¹ M_B + λ⁻¹ t^{δ} M₂ + o(t^{δ}).

Step 2 (combs to non-combs). Let 𝒞 be the set of combs and 𝒩 the other trees. M_B(𝒞, 𝒩) = 0 (B3(a)). M₂(𝒞, 𝒩) ≠ 0:
for the comb T₀ = M(x₁, M(x₂, … M(x_{n−1}, x_n) …)), the virtual Merge of the cherry M(x_{n−1}, x_n) lands in P₂, and
External Merge back gives N₀ = M(M(x_{n−1}, x_n), T₀∖{x_{n−1}, x_n}); both children of its root have at least two
leaves (n − 2 ≥ 2), so N₀ is not a comb. Hence B_𝒞𝒩(t) = O(t^{δ}) and B(T₀, N₀) ≥ λ⁻¹ t^{δ}.

Step 3 (the left vector on non-combs). By F3 and F5, ψ_τ (normalised to sum 1) is a positive left eigenvector of
B(t) for μ(t) = (λ(t) − 1)/t^{h₁} → n + 2, and on 𝒩 it satisfies ψ_𝒩 (μ − B_𝒩𝒩) = ψ_𝒞 B_𝒞𝒩. As t → 0,
B_𝒩𝒩 → M_B(𝒩, 𝒩), whose spectral radius is at most n − 2 (B5), so for small t the series
(μ − B_𝒩𝒩)⁻¹ = Σ_{k ≥ 0} B_𝒩𝒩^k / μ^{k+1} converges, is entrywise nonnegative, and tends to
(n + 2 − M_B(𝒩, 𝒩))⁻¹. Therefore ψ_𝒩 = ψ_𝒞 B_𝒞𝒩 (μ − B_𝒩𝒩)⁻¹ = O(t^{δ}), and, keeping only the k = 0 term,
ψ(N₀) ≥ ψ(T₀) B(T₀, N₀)/μ ≥ c₁ t^{δ}, because ψ_𝒞 tends to the uniform law on the combs (proof of (B)).

Step 4 (the stationary law). η_τ tends to a positive vector (proof of (B)), so π_t(𝒩)/π_t(τ) = Σ_𝒩 ψη / Σ_τ ψη lies
between two positive multiples of t^{δ}. By F3, π_t(ν)/π_t(τ) = O(t^{h₁}), and h₁ > δ by Step 0(b). Together these
give the two bounds on 1 − π_t(combs) = π_t(𝒩) + π_t(ν). Finally, h_k = H(k/n) = (k/n)(ln(n/k) + 1) + O(n⁻²) for
fixed k, so h₂ − h₁ = (ln n + 1 − 2 ln 2)/n + O(n⁻²). ∎

*Check (`src/run.py rate 7` → `results/rate_b6.json`; exact lumped chains, 80-digit arithmetic).* Between t = 10⁻²⁰
and t = 10⁻³⁰, the slope of log π_t(non-comb trees) against log t is 0.1306, 0.1726, 0.1866, 0.1879 for n = 4, 5, 6, 7
(h₂ − h₁ = 0.1308, 0.1726, 0.1860, 0.1882), and the mass off the trees at t = 10⁻³⁰ is 8 × 10⁻¹⁷ to 4 × 10⁻¹²,
of order t^{h₁}.
