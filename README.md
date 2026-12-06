# Costs for the Merge Markov chain, for any number of leaves

In Marcolli and Xiao's model of syntax [MX26], the action of Merge on workspaces (forests of binary trees whose
leaves are lexical items) is the Hopf algebra Markov chain

$$\mathcal K = \mathbb K \star \mathrm{id}, \qquad \mathbb K = \Pi^{(1)} + \mathcal B^+ \circ \Pi^{(2)},$$

on Xiao's Hopf algebra of binary forests [Xia26]. They show that this is the form the algebra determines, and in §5
they leave two things open: "an optimal choice of a cost function, somehow naturally determined by the algebra of the
system, that would lead to the expected dominance of structure-formation by External Merge and transformation by
Internal Merge", and "a full analysis of the dynamical properties of the Markov chain $\mathcal K$ itself". Nikash
Gupta's 2026 SURF project studied such chains (External, virtual and Sideward Merge, with costs by Merge type or by
entropy) on small workspaces, and was extending the computations to any number of leaves.

I study $\mathcal K$ for every number $n$ of leaves. The stationary law is that of the Hopf algebra Markov chain
([MS25] §3: rescale by the Perron–Frobenius eigenvector, so that $\pi = \psi\eta$). Every term of $\mathcal K$ carries
a weight $t^{\mathrm{cost}}$, and $t \to 0$ is the limit of strong cost.

## Results

In $\mathcal K$, Internal Merge is not a single step. Virtual Merge puts the phrase $T_v$ into the workspace as a
component of its own, and External Merge then joins it back at the root ([MX26] §5). A cost charged on workspaces
therefore charges each movement at the two-component workspace it passes through, and the cheapest of these
workspaces decide which movements survive a strong cost.

### (A) Weighting the coproduct terms gives all trees, uniformly

Each term of $\mathcal K$ comes from a term $F_S \otimes R_S$ of the coproduct: $F_S$ is the forest of maximal
subtrees with leaves in a set $S$, and $R_S$ is what remains. I weighted each term by $t^{c}$, with $c$ the number of
trees in $F_S$ and $R_S$ together, minus one: the grading by number of components of [MX26] §2.1, applied to the
coproduct term. From a workspace with $b$ components, an identity term or External Merge then costs $b-1$, virtual
Merge costs $b$, and Sideward Merge $b$ or $b+1$. I proved that for every $n$, as $t \to 0$, the stationary law of
$\mathcal K$ tends to the uniform law on the $(2n-3)!!$ trees. This is the limit that [MS25] Thm 13.2 gives for the
2025 chain. At order $t^2$, a tree changes by a cut followed by a join at the
root. These are the Internal Merge moves of [MS25], whose in- and out-degrees agree (their Prop. 2.3), plus two moves
that cut one of the root's two halves and so return the same tree. So in-degree equals out-degree at every tree, and
the law on trees is uniform as in [MS25] Prop. 5.5.

I also showed what the rescaled chain does as $t \to 0$. From a workspace with $b \ge 2$ components the next step is
External Merge with probability $1 - O(t^{b-1})$. A tree is left with probability $(2n-2)t^2 + O(t^3)$, almost always
by virtual Merge, and External Merge then joins the piece back. So External Merge forms the trees and Internal Merge
alone moves between them (Corollary A′). Two of the $2n-2$ cuts return the same tree, so the tree actually changes at
rate $(2n-4)t^2$. How strong the cost must be grows with $n$: the mass off the trees is $(2n-2)t^2 + O(t^3)$, and at
$t = 0.1$ it is 9% for $n = 4$ and 28% for $n = 12$.

The weight depends on the result of a term only through its number of components. Up to a diagonal change of scale,
which leaves the rescaled chain and its stationary law unchanged, it is therefore the same as charging $b_0 - 1$ at the
workspace a step starts from, plus one unit for each grafting $\mathcal B^+$, that is, for each External or Sideward
Merge. From a tree, a Sideward Merge term has three trees in $F_S \otimes R_S$ and a virtual Merge term two, so it
costs one more. Charging $b_0 - 1$ alone does not give the uniform limit: Sideward Merge from a tree then costs
nothing, like virtual Merge, and in the computations the limit on trees is not uniform for $4 \le n \le 12$. One unit
on Sideward Merge alone also restores the uniform limit, at order $t$ instead of $t^2$ (proved in `proofs/limits.md`).
So the coproduct weighting is one cost from the algebra that gives this picture, not the only one, and I have not
looked at whether it is optimal in the sense of [MX26] §5. A cost of Merge operations defined from the algebra already appears in
[MLH25] Def. 7.1, built from the grading by number of leaves and the number of components the merged material comes
from; under it External and Internal Merge are the only operations of cost zero, and every form of Sideward Merge costs
more ([MLH25] Prop. 7.2). [MS25] §11 also discusses costs under which Sideward Merge is dearer than External and
Internal Merge.

### (B) The entropy cost selects combs, slowly

With the Shannon entropy of the leaf partition as the cost ([MS25] (13.4)), moving a phrase with $k$ of the $n$ leaves
passes through a workspace split $\lbrace k, n-k\rbrace$ and pays $h_k = H(k/n)$, where $H(p) = -p\ln p - (1-p)\ln(1-p)$. Moving a
single leaf is cheapest, and moving $k \ge 2$ leaves carries an extra factor $t^{h_k - h_1}$. I proved that at leading
order the dynamics on trees moves single leaves to the root, and that for every $n \ge 4$ the stationary mass
concentrates on the $n!/2$ combs (trees in which every internal vertex has a leaf child): every other tree loses all its
mass as $t \to 0$. Moving single leaves to the root turns any tree into a comb and keeps combs combs ([MS25]
Prop. 5.2). Counted with multiplicity, each comb has $n+2$ such moves out and receives $n+2$ from combs, while on the
other trees these moves have spectral radius at most $n-2$.

The limit is reached slowly. I proved that the other trees lose their mass only like $t^{h_2 - h_1}$ (Proposition B6),
and $h_2 - h_1$ lies between 0.13 and 0.19 for $4 \le n \le 10$ and tends to 0 like $(\ln n)/n$. The factor in front
matters as well: at $t = 10^{-6}$ the mass off the combs is about $t^{h_2-h_1}$ for $n = 4$ but about
$9t^{h_2-h_1}$ for $n = 12$. In the computations, at moderate cost the combs even get less than their uniform share.
At $n = 12$ they hold 0.1% of the tree mass at $t = 10^{-2}$ (1.7% under the uniform law), reach their uniform share
near $t = 10^{-4}$, and still hold only 10% at $t = 10^{-6}$. At a fixed cost, the mass on single trees falls as $n$
grows.

### Identity terms

$\mathcal K$ has $b_0(F)$ identity terms at each workspace $F$. If they are dropped, as the 2025 chain drops identity
moves, no step goes from a tree to a tree, so under any positive weights at most half of the stationary mass is on
single trees: a chain that always leaves a set spends at most half of its time there. In the computations this mass
tends to one half under every cost in the table.

### Exact computation

$\mathcal K$ does not reduce to leaf partitions from $n = 4$ on (from the balanced 4-leaf tree 8 terms go to the
partition $\lbrace 3,1\rbrace$, from the comb 6), but it does reduce exactly to unlabelled forest shapes. I computed the reduced
chain for every $n \le 14$ (6,959 shapes at $n = 14$) and the stationary laws for $n \le 12$.

| n | entropy, t = 10⁻² | entropy, t = 10⁻⁴ | entropy, t = 10⁻⁶ | coproduct, t = 10⁻¹ | coproduct, t = 10⁻² |
|---|---|---|---|---|---|
| 4 | 0.672 (0.63) | 0.958 (0.74) | 0.997 (0.83) | 0.913 (0.72) | 0.999 (0.79) |
| 6 | 0.543 (0.17) | 0.866 (0.39) | 0.982 (0.65) | 0.856 (0.20) | 0.999 (0.36) |
| 8 | 0.479 (0.04) | 0.756 (0.17) | 0.940 (0.43) | 0.803 (0.04) | 0.998 (0.13) |
| 10 | 0.441 (0.007) | 0.667 (0.06) | 0.871 (0.23) | 0.756 (0.004) | 0.998 (0.04) |
| 12 | 0.414 (0.001) | 0.605 (0.02) | 0.791 (0.10) | 0.715 (0.0004) | 0.998 (0.01) |

The table gives the stationary mass on single trees, with the share of combs among them in brackets. Uniform on trees
would give the comb share $(n!/2)/(2n-3)!!$, which is 0.80, 0.38, 0.15, 0.05 and 0.02 for these $n$. Identity terms are
kept. `results/table.tsv` also has the component costs, with and without the Sideward Merge unit.

## What this suggests

A cost that charges a movement by the size of what moves keeps only single-leaf movement at strong cost. Weighting the
coproduct terms by their number of components keeps all of Internal Merge. The next questions are what such costs do
in the chain with traces of movement in [MX26] §4, where the workspace in between keeps a trace of the moved phrase,
what the cost of [MLH25] Def. 7.1 does in $\mathcal K$, and which costs of this kind give the same picture in general.

## Conventions

- Workspaces are forests of nonplanar binary trees with distinct leaf labels. The all-singletons workspace is a state,
  since virtual Merge reaches it.
- Terms of $\mathcal K$ are counted with multiplicity, one term per subset of leaves ([Xia26] Prop. 2.1). Every term is
  an identity term, a virtual Merge, an External Merge or a Sideward Merge.
- The entropy cost depends only on the source workspace; charging the target instead gives a similar matrix and the
  same stationary law. The coproduct cost depends on the type of the term and on its result.
- The code reproduces the 2025 chain's $n = 4$ matrix [MS25] (9.14), its eigenvalue 6.9656 and the numbers in (9.15).

## How to check

```
git clone https://github.com/Suzukiritsu/merge-chain-costs && cd merge-chain-costs
uv venv && uv pip install -r requirements.txt
.venv/bin/python verify.py           # recomputes the result files from the definitions in PROBLEM.md (under two minutes)
.venv/bin/python src/selftest.py     # the fast move enumeration equals the subset definition for n <= 6
.venv/bin/python src/run.py rate 7   # Proposition B6 numerically, with 80-digit arithmetic (about 20 seconds)
```

- `PROBLEM.md`: the definitions, with the section numbers of the sources.
- `proofs/limits.md`: proofs of (A) (for the coproduct cost and for the component cost with the Sideward Merge unit),
  Corollary A′, (B), Proposition B6 and the bound for dropped identity terms.
- `results/`: the reduced chains (`lumped/`), the stationary laws (`table.tsv`, which also has the component costs and
  the rows without identity terms), Corollary A′ under both costs (`corollary_a.json`) and Proposition B6
  (`rate_b6.json`). `src/run.py` recomputes all of them.

## Tools

Code written with Claude Code. Weighting the coproduct terms by their number of components, the cost used in (A), was
suggested by an AI model reviewing an earlier draft.

## References

- [MX26] M. Marcolli, E. Xiao, *Hochschild cocycle and universality of Merge*, arXiv:2611.20305 (2026).
- [Xia26] E. Xiao, *A Hopf algebra on nonplanar binary forests*, arXiv:2603.20598 (2026).
- [MS25] M. Marcolli, D. Skigin, *Merge on workspaces as Hopf algebra Markov chain*, arXiv:2512.18861 (2025).
- [MLH25] M. Marcolli, R. K. Larson, R. Huijbregts, *Extension Condition "violations" and Merge optimality
  constraints*, arXiv:2511.22582 (2025).
- N. Gupta, *Virtual Merge models in Hopf algebra Markov chains*, Caltech SURF 2026 abstract.
