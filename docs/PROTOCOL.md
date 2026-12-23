# The proof system as implemented: Π_IOR v2 with the BitZ commitment, compiled by Fiat–Shamir

This document specifies the non-interactive argument that this repository implements, as **one
protocol**: the statement it proves, the interactive protocol Π_IOR v2, the commitment BitZ that
holds its two committed oracles, and the Fiat–Shamir transform that makes it non-interactive. It
gives every message, challenge, check, parameter and error term, so that a reader with the code
and this document can check what the code does.

- **Origin.** The system is adapted from Spain [Spain], with Spain's commitment replaced by BitZ
  [BitZ]. Π_IOR v2 extends Spain's back-end with exact rows, committed weights, uncommitted
  product blocks and a typed witness encoding.
- **Proofs.** The soundness statements below rest on proofs that are not yet published; proofs
  are available from the authors. Published results are cited where they are used.
- **Scope.** Only what the code runs is specified. The byte layouts of the instance files, the
  shape record and the compact matrix files are in `docs/FORMAT.md`, cited by section.
- **Implementation choices.** The prover and the verifier may hold the explicit matrices in memory
  or stream them from the compact files, the prover may make a template's rows as it needs them
  (§3.12), and both may keep the witness oracle in memory or on disk, and evaluate
  the openings with or without their full-length vectors. The messages, the challenges and the
  checks do not depend on any of these choices. Whether the instance gives its matrices by explicit
  lists or by templates is not such a choice: the two are different statements (§4.8).

Notation: `Z` the integers, `Q` the rationals, `[a, b)` an integer interval, `log` is `log₂`.
Section numbers `§n` are this document's.

---------------------------------------------------------------------------------------------

## §0. Conventions

### §0.1 Fields

- **`F_q`.** `q` is a 128-bit prime drawn per proof (§4.1, §6.3). Elements are represented in
  `[0, q)`; $\mathrm{lift}_q(x)$ is that representative read as an integer. A rational with a
  power-of-two denominator, $a/2^e$, is mapped to $a\cdot 2^{-e} \bmod q$.
- **`K = GF(2^128)` in GHASH form:** $\mathbb F_2[x]/(x^{128}+x^7+x^2+x+1)$. An element is a
  `u128` whose bit `i` is the coefficient of $x^i$. Addition is XOR; multiplication is carry-less
  multiplication with reduction. The $\mathbb F_2$-basis used for packing is $\beta_v = x^v$,
  $v < 128$. In characteristic 2, $-1 = 1$ and $\mathrm{eq}(a,b) = \prod_i (1 + a_i + b_i)$.
- **`ζ`**, a fixed generator of $K^\times$ (order $2^{128}-1$): the smallest `u128` $\ge 2$
  with $\zeta^{(2^{128}-1)/p} \ne 1$ for every prime $p$ dividing $2^{128}-1$ (these are 3, 5,
  17, 257, 641, 65537, 274177, 6700417, 67280421310721). This is $\zeta = x$ (the `u128` value 2).
  The Round-2 range check of BitZ (§5.5) needs $\mathrm{ord}(\zeta) > (q'-1)\cdot\ell_1$.

### §0.2 Indices, multilinear extensions, sum-checks

- **Little-endian indices.** An index $p \in [0, 2^L)$ is identified with
  $(p_0,\dots,p_{L-1}) \in \{0,1\}^L$, $p = \sum_j p_j 2^j$. When a point is split as
  $(X_{lo}, X_{hi})$, $X_{lo}$ holds the low-index variables.
- **Multilinear extension (MLE).** For $v \in F^{2^L}$, $\tilde v(X) = \sum_p v_p\,\mathrm{eq}(X,p)$
  with $\mathrm{eq}(X,p) = \prod_j \big(X_j p_j + (1-X_j)(1-p_j)\big)$. A vector shorter than
  $2^L$ is padded with zeros.
- **Sum-check.** Variables are bound in increasing index order ($X_0$ first). In round $j$ the
  prover sends $h_j(Z) = \sum_{\text{rest}} F(r_0,\dots,r_{j-1}, Z, \text{rest})$ as its $d+1$
  coefficients, constant term first, $d$ being the stated degree bound. The verifier checks
  $h_0(0) + h_0(1) = \text{claim}$ and $h_j(0) + h_j(1) = h_{j-1}(r_{j-1})$, draws $r_j$, and
  the reduced claim is $h_{\text{last}}(r_{\text{last}})$. All coefficients are sent
  (`rounds=coefficients` in §6.1).
- **Folding.** $\mathrm{Fold}(U,\alpha)$ maps a matrix with $2^c$ columns to one with $2^{c-1}$:
  $\mathrm{Fold}(U,\alpha)[\cdot,m] = (1-\alpha)U[\cdot,2m] + \alpha U[\cdot,2m+1]$. Folding by
  $(\alpha_1,\dots,\alpha_c)$ gives $\sum_x \mathrm{eq}(\alpha,x)\,U[\cdot,x]$.
- **Reshaping.** For $f$ of length $2^{c+k}$, $\mathrm{Mat}_c(f)$ is the $2^k\times 2^c$ matrix
  with $\mathrm{Mat}_c(f)[y,x] = f[x + 2^c y]$: the column index holds the low $c$ variables.
- **`eq` on a range.** $\sum_{i \in [b, b+n)} \mathrm{eq}(x, i)\cdot(\dots)$ and every table of
  $\mathrm{eq}(x,\cdot)$ on an integer range are computed by splitting the range into at most
  $2\lceil\log n\rceil + 2$ dyadic intervals $[u2^e, (u+1)2^e)$, on each of which
  $\mathrm{eq}(x, u2^e+v) = \mathrm{eq}(x_{<e}, v)\cdot\mathrm{eq}(x_{\ge e}, u)$.
  The evaluation of templates uses two other algorithms on ranges, `prefix` and `shift_diag`
  (§4.7.5).

### §0.3 Encodings of messages

| Data | Bytes |
|---|---|
| element of `F_q` or of `K` | 16, little-endian (`F_q` elements as their lift) |
| polynomial | its coefficients, constant term first |
| element of the tensor algebra $K\otimes K$ (§5.8) | its 128 columns, 16 bytes each |
| integer (`S`, `μ′`, `μ_col`) | 4-byte little-endian length of the magnitude, one sign byte (0 for $\ge 0$, 1 for $<0$), the magnitude little-endian; canonical (no leading zero byte; zero has length 0 and sign 0) |
| Merkle digest | 32 bytes |
| grinding nonce, query position | `u64` little-endian |

A received field element must be canonical (below `q`, for `F_q`); a received integer must be
canonically encoded.

### §0.4 The parameter set of the run (F47)

The run uses the parameter set **F47** only. A second set, F63 ($F_x = 63$, $b_w = 88$,
$\varepsilon = 2^{-40}$, $T = 2^{-39}$), exists in the code and is not run.

| Parameter | Value at F47 |
|---|---|
| activations grid $D_x = 2^{F_x}$ | $F_x = 47$ |
| witness width $b_w$ | $72 = F_x + 25$ |
| accuracy $\varepsilon$ | $2^{-24}$ (as a rational: $1/16777216$) |
| margin threshold $T$ | $2^{-23} = 2\varepsilon$; its numerator $a_T = T\cdot D_c = 2^{52}$ |
| weights grid $D_\theta = 2^{F_\theta}$, width $b_\theta$ | $F_\theta = 32$, $b_\theta = 38$ |
| coefficients grid $D_c = 2^{F_c}$ | $F_c = 75$ |
| $D_g = \max(D_x, D_\theta)$, $G = D_c^2 D_g^2$ | $F_g = 47$, $G = 2^{244}$ |
| coefficient bound $N_X$ | $2^{96}$ |
| public-value bound $R_{pub}$ | $2^{24}$ |
| $R_w = 2^{b_w-1-F_x}$, $R_\theta = 2^{b_\theta-1-F_\theta}$, $r_0$ | $2^{24}$, $2^{5}$, $r_0 = 24$ |
| $\theta_{split}$ (both oracles) | $6/10$ |
| Ligerito rate, queries per level | $1/4$, $t_i = 148$ |
| hash | SHA-256 |
| model | GPT-2 small, 124,439,808 parameters, vocabulary $V = 50257$ |
| request | 512 prompt tokens, 512 greedy reply tokens; 1024 fed tokens; $n_{dec} = 512$ decisions |

The instance's sizes are fixed by the verifier's build of the circuit for this shape; the run
prints them with the error budget (Appendix B).

| Size | Value for this shape |
|---|---|
| $n_w^{used}$ | **[printed by the run]** (projected: $1{,}819{,}452{,}416$) |
| $k_w$, $k$, $s$, $\kappa$ | **[printed by the run]** (projected: $31$, $32$, $31$, $25$) |
| $n_\theta^{used}$, $k_\theta$ | $124{,}439{,}808$, $27$ |

Values marked **[printed by the run]** in this document are the run's own output for this shape.
The projections beside them are computed from the circuit's size formulas, with the packed
placements of §3.4.2.

---------------------------------------------------------------------------------------------

## §1. The statement proved for the run

### §1.1 The relation

The instance (§3) fixes an assignment layout $z \in Q^n$, $n = 2^k$, and two R1CS structures over
it: the **approximate rows** $(A, B, C)$, $m$ rows, and the **exact rows**
$(A^{ex}, B^{ex}, C^{ex})$, $m_{ex}$ rows. Let $E := (Az)\circ(Bz) - Cz$ on the approximate rows.

- **Honest side.** The prover knows a witness with $\lVert E\rVert_2 \le \varepsilon$ on the
  approximate rows and $(A^{ex}z)\circ(B^{ex}z) - C^{ex}z = 0$ exactly over $Q$ on the exact rows.
- **The verifier is convinced of** the same: $\lVert E\rVert_2 \le \varepsilon$ and exactness.
- **The committed values** of $z$ are of two oracles: the weights $\theta$ (committed once per
  model, §5.2) and the per-run witness $w$. Every other value of $z$ is public or a product value
  computed from committed or public factors (§3.2).

### §1.2 The statement for the run

For the prompt's 512 token ids and the claimed reply's 512 token ids, an accepted proof states,
except with the knowledge error of §2:

- **A committed forward pass.** There is a forward pass of GPT-2 over the 1024 fed tokens (the
  prompt, then the claimed reply) that uses the committed weights, which are the published weights
  rounded to the grid $2^{-32}$ (§5.2). Every approximate step of the pass is accurate within
  $\varepsilon = 2^{-24}$ (the 2-norm over all approximate steps together), and every exact step
  holds exactly.
- **The margin bound.** With $z_{p,k}$ the committed rounded logits at decision $p < 512$ (the
  logits of fed position $511 + p$) and $y_p$ the claimed reply token, for every $p$ and every
  $k \ne y_p$:

  $$z_{p,y_p} - z_{p,k} \;\ge\; T - \varepsilon \;=\; 2^{-24}.$$

- **Hence, since $T > \varepsilon$:** each claimed reply token is the unique argmax of the logits
  of the committed forward pass, and the claimed reply is the greedy continuation of the prompt for
  that pass.

The honest prover refuses a reply at which two committed logits are within $T = 2\varepsilon$ of
each other (§4.9).

### §1.3 What the statement does not say: the disclaimer

The run is published with this disclaimer:

> The proof shows that each claimed reply token is the unique argmax of the logits of a committed
> forward pass of GPT-2. That pass uses the committed weights, and every approximate step is
> accurate within `ε = 2^−24` (2-norm over all approximate steps together). The proof does not by
> itself show that the reply equals float GPT-2's greedy reply. At a position where float GPT-2's
> two highest logits differ by less than about `2.2·10⁻⁴` (a first-order estimate from 512 measured
> decisions), a cheating prover could claim the second token. An analysis that bounds this, and
> the parameters that exclude it, exist and can be added. Fidelity to float GPT-2 is outside the
> proof's statement.

The number is $\hat g_{all}\cdot\varepsilon + \hat\delta_{fid} = 3{,}096.3\cdot 2^{-24} + 3.80\cdot
10^{-5} = 2.23\cdot 10^{-4}$: the largest measured first-order gain of a cheating prover over all
competitors, times $\varepsilon$, plus the largest measured gap between the circuit's margins and
float GPT-2's, on a sample of 512 decisions. It is a sample estimate, not a bound.

---------------------------------------------------------------------------------------------

## §2. Soundness

### §2.1 The bound

> **Soundness.** For one proof (one reply), against any prover that makes at most $Q$ queries to
> SHA-256, modelled as a random oracle: the probability that the verifier accepts a proof whose
> statement is false is at most
>
> $$(Q_{st} + t^*)\cdot\kappa^* \;+\; \frac{3N^2 + N}{2^{257}},\qquad N := h_\theta + Q + N_V.$$
>
> - $\kappa^* \le 2^{-100}$ is the largest round-by-round error of any round after its grinding
>   (§6.8, Appendix B).
> - $Q_{st} \le Q$ counts the prover's queries that can move a transcript: those whose input has
>   the tag `init`, `absorb`, `after` or `pow` (§6.1).
> - $t^*$ is the number of rounds with a non-trivial challenge. It is fixed by the parameters, and
>   $t^* \le N_V$.
> - $N_V$ is the number of SHA-256 calls that one verification makes, and
>   $h_\theta = 2^{d_\theta+1} - 1$ the number that compute `cm` from the published weights
>   ($d_\theta$ the depth of the weight tree). Both enter only the second term.
> - For $n$ proofs from the same queries, replace $t^*$ by $n\,t^*$ and $N_V$ by $n\,N_V$.

**Reading the bound.**
- **The error is $2^{-100}$ per query.** As $Q_{st} \le Q$, the bound is at most
  $(Q + t^*)\cdot 2^{-100}$ plus the second term. For example, $Q = 2^{64}$ gives about $2^{-36}$.
- **The second term is negligible.** It is below $2^{-127}$ whenever $N \le 2^{64}$, and at most
  $N\cdot 2^{-100}$ whenever $N \le 2^{100}$.
- **A prover that makes no query** succeeds with probability at most $t^*\cdot 2^{-100}$ plus the
  second term. At this shape $t^* < 2^{11}$: the IOR has $s + k + \kappa + k_\theta + k_w + 4$
  rounds with a challenge, and each opening fewer than 750. So the floor is below $2^{-89}$.
- **A simpler, looser form.** The bound implies $(h_\theta + Q + N_V)\cdot 2^{-99}$ for
  $N \le 2^{100}$. That form charges $h_\theta$ and $N_V$ at $2^{-99}$ each, so it overstates the
  floor (about $2^{-74}$ here, from $h_\theta$). Use the form above.

**The terms at the run's parameters.**
- **$d_\theta = 24$,** so $h_\theta = 33{,}554{,}431 \approx 2^{25}$. It depends only on the weight
  parameters, not on the number of tokens.
- **$N_V$ counts calls of SHA-256 on whole messages,** since the random oracle is queried once per
  message, whatever its length. It includes every call that one verification makes: the
  transcript's absorbs, challenges and grinding checks, the Merkle paths, and the hashes that
  compute $H(\text{instance})$ when the verifier computes it.
  - At this shape, $N_V$ = **[printed by the run]**. It is 19,695 for a 32-token prompt and a
    32-token reply, and grows slowly with the size.
  - $N_V$ enters only the second term.

### §2.2 What "false" means

"False" means that the extracted witness is invalid. Otherwise, each reply token is the unique
argmax of the logits of a forward pass that uses the published weights and is accurate within
$\varepsilon = 2^{-24}$, as §1.2 states (see the disclaimer, §1.3). More precisely, an accepted
proof fails to be sound when either of these fails:

- its extracted witness is valid for the statement (§1.1, §1.2);
- its extracted weights are the vector that its `cm` denotes, the same for every proof with that
  `cm`; with `cm` computed from the published weights, they are the published weights.

### §2.3 Basis

> **Basis.** Proved in the random-oracle model, with one recorded deviation: challenge primes are
> accepted by the Baillie–PSW test, which is not proved correct for 128-bit numbers, while the
> proof assumes an exact test. No other assumption is made: there is no trusted setup, and no
> algebraic hardness assumption. The proof is not zero-knowledge.

- Each run reveals evaluations of $\theta$ and of $w$ at challenge points.
- **The deviation, precisely.** With the Baillie–PSW test alone, the bound carries the fraction of
  Baillie–PSW pseudoprimes among accepted candidates. That fraction is not known to be 0. (§6.3.)

### §2.4 Statistical and computational parts

- **The interactive protocol's error is statistical.** Every round's round-by-round error is at
  most $2^{-100}$ after grinding. `error_budget()` asserts it row by row, at the run's parameters,
  in the prover and in the verifier, before the transcript starts (§6.8, Appendix B).
- **The published proof's bound is in the random-oracle model.** Its first term grows with the
  number $Q_{st}$ of the prover's hash queries: that is the computational part. Its second term
  bounds the hash collisions; with it, the compiler's constant is $c_H = 2$ for the hash format
  of §6 as written (proofs available from the authors). The compilation follows the BCS transform
  [BCS16].

### §2.5 Where $\kappa^*$ comes from

**The rows at $2^{-100}$, which set $\kappa^*$** (Appendix B):
- Ligerito's query rounds: $148\cdot\log_2(5/8) = -100.35$ per level, in both openings;
- BitZ Round 1 after its $r_1 - 18$ grinding bits: about $-100.6$ at $L = 37$ (the witness
  opening; $-100.61$ at $L = 33$, the weight opening);
- Ligerito's level sum-check rounds: $\log_2 N_i - 128$, at most $-100$ without grinding when
  $N_i \le 2^{28}$, and ground to at most $-100$ otherwise.

**Everything else is far below.** All Π_IOR and Π_prod rounds together are below $2^{-116}$. The
$q \leftarrow P$ row at F47 is $6/\lvert P\rvert < 2^{-117}$, and every other BitZ row is below
$2^{-110}$.

### §2.6 Scope: which statements the bound covers

- **The prover may choose the statement after seeing the hash:** the prompt (if the deployment
  lets it), the reply tokens and the remaining public values.
- **The bound holds over the admissible class:** statements of the verifier's own build of the
  instance (§3.8) that pass the format check (§3.8), use the pinned `cm`, and pass
  `assert_parameters()` (§3.11).
- **The error bounds are uniform over the admissible class.** No row of the error budget depends
  on an instance's own data beyond its parameters (the $q\leftarrow P$ row uses the uniform floor
  $t(F_g, r_0)$, §6.8).

---------------------------------------------------------------------------------------------

## §3. The instance

The instance is everything the verifier uses besides the proof: the two row structures (explicit
lists, templates or both, and block descriptors), the layout of $z$, the product, rounding and
margin blocks, the grids and widths, $\varepsilon$, the public values, the token ids, and `cm`. All
of it is bound in $H(\text{instance})$ (§4.8) or in `serialize(params)` (§6.1).

### §3.1 Grids and widths

Three powers of two:

| Grid | Symbol | What lies on it |
|---|---|---|
| activations | $D_x = 2^{F_x}$ | every committed value of $w$ is $f/D_x$, $f \in Z$ |
| weights | $D_\theta = 2^{F_\theta}$ | every committed value of $\theta$ is $t/D_\theta$, $t \in Z$ |
| coefficients | $D_c = 2^{F_c}$ | every entry of the six matrices is $a/D_c$, $a \in Z$, $\lvert a\rvert \le N_X$ |

- $D_g := \max(D_x, D_\theta)$ and $G := D_c^2 D_g^2$. Every public value of $z$ and every entry
  of a public factor is $a/D_g$ with $a \in Z$. A row sum $(Mz)_r$ is an integer over $D_c D_g$,
  so every residual lies in $(1/G)\,Z$.
- **Widths.** Each oracle has one exact width: $b_w$ for $w$, $b_\theta$ for $\theta$, with
  values $f \in [-2^{b_w-1}, 2^{b_w-1})$ and $t \in [-2^{b_\theta-1}, 2^{b_\theta-1})$. No width is
  rounded to a power of two.

### §3.2 The column cube: four kinds of columns

$n = 2^k$; a column index $c \in [0, n)$ is little-endian. Every column is of exactly one kind:

1. **Weight block $\Theta$:** $c = c^*_\theta\cdot n_\theta + x$, $x \in [0, n_\theta)$,
   $n_\theta = 2^{k_\theta}$; $z_c = \theta[x]$.
2. **Witness block $W$:** $c = c^*_w\cdot n_w + x$, $x \in [0, n_w)$, $n_w = 2^{k_w}$;
   $z_c = w[x]$.
3. **Product columns:** the image of each product block's placement in the cube (§3.5). They hold
   the exact products $Y^{(p)} = X^{(p)} W^{(p)}$ over $Q$. **No value of a product column is
   committed or sent.**
4. **Public columns:** every other column. They hold the constant 1 at $c_{one}$, the range
   column $c_R$ of the margin block (§3.7), the values of the public segments `in` and `out`, and
   $0$ elsewhere.

- The two oracle blocks are aligned subcubes, disjoint from each other; the product columns are
  disjoint from both and from each other.
- The kinds are a partition of the columns by **images**, not by bounding boxes: a column inside a
  product block's piece that is not in its image (a gap, when $M_p < 2^a$) is public (value 0, or
  a public segment's value) or a position of $\Theta$ or $W$.
- The variables of an oracle sit below its $n_\star^{used} \le n_\star$ ($\star \in \{\theta,
  w\}$). No matrix entry and no placement reaches a position at or past $n_\star^{used}$.

### §3.3 Two row structures

- **Approximate rows** $(A, B, C)$, $m$ rows, and **exact rows** $(A^{ex}, B^{ex}, C^{ex})$,
  $m_{ex}$ rows, over the same $z$. The six matrices are numbered
  $M_0,\dots,M_5 = A, B, C, A^{ex}, B^{ex}, C^{ex}$.
- **Size.** $s := \max(\lceil\log m\rceil, \lceil\log m_{ex}\rceil)$, $s \ge 1$; both structures
  are padded with zero rows to $2^s$ rows.
- **Building them.** An explicit row's index in its structure is its rank among the rows of its
  class in the compiler's order; a template's rows are where its row addresses put them (§3.12). Zero
  rows may be inserted anywhere to align blocks. Both structures are part of the verifier's own
  build.
- **Class of a row.** A row may be exact only if its honest residual is zero on every input on
  which the all-approximate circuit is satisfiable. The class is fixed by the circuit, never by the
  data. This is the compiler's duty; the loader cannot check it.
- **Constants inside a factor.** A position inside a factor's placement that the model fixes to
  zero must be forced to zero by an exact row or lie outside the factor's support (§3.5.3); one
  that the model fixes to a nonzero constant must be forced by an exact row. This too is the
  compiler's duty.

### §3.4 Placements and pieces

#### §3.4.1 Placements by pieces

A **placement** of a matrix with row index $i$ and column index $j$ is a list of **pieces**
$(i_0, i_1, j_0, j_1, \mathit{inner}, a, \mathit{base})$. A piece places the sub-matrix
$[i_0, i_1)\times[j_0, j_1)$ at the positions

- $\mathit{inner} = \texttt{row}$: $\mathrm{pos}(i,j) = (\mathit{base} + (j - j_0))\cdot 2^a +
  (i - i_0)$, which needs $i_1 - i_0 \le 2^a$;
- $\mathit{inner} = \texttt{col}$: $\mathrm{pos}(i,j) = (\mathit{base} + (i - i_0))\cdot 2^a +
  (j - j_0)$, which needs $j_1 - j_0 \le 2^a$.

Positions are indices into the oracle block ($x$) for a factor, a bias or a rounding output, into
the column cube ($c$) for a product block, and into a row cube for rows. The pieces of a placement
by pieces partition the matrix, and the map is injective. A transposed use of a stored matrix is a
placement with $\mathit{inner}$ exchanged (and $(i_0,i_1)$ with $(j_0,j_1)$).

**Separability.** At a point $u$ of the cube, with $u_{in}$ the low $a$ coordinates and $u_{out}$
the rest, $\mathrm{eq}(u, \mathrm{pos}(i,j)) = \alpha(i)\,\gamma(j)$ with no carry:

$$\mathit{inner}=\texttt{row}:\ \alpha(i) = \mathrm{eq}(u_{in}, i - i_0),\ \gamma(j) =
\mathrm{eq}(u_{out}, \mathit{base} + j - j_0);\qquad \mathit{inner}=\texttt{col}:\ \alpha(i) =
\mathrm{eq}(u_{out}, \mathit{base} + i - i_0),\ \gamma(j) = \mathrm{eq}(u_{in}, j - j_0).$$

#### §3.4.2 The packed placement `dyadic-tril`

A **packed** placement places the lower triangle $\mathrm{tril}(d) = \{(i,j) : j \le i + d\}$ of
an $R\times C$ matrix with no gap. Its parameters are $R, C$ (`u64`), $d$ (`i64`),
$\mathit{inner}$, $\tau \in \{0, 1\}$ (transposed use) and $B$ (`u64`, the first position). The
verifier generates the pieces from the parameters with this code, which is normative; it never
takes pieces from the prover.

```python
def tri(L, oi, oj, inner):
    # Delta_L = {(i, j) : 0 <= j <= i < L}, shifted by (oi, oj)
    if L == 0:
        return []
    if L == 1:
        return [(oi, oi + 1, oj, oj + 1, 0)]
    h = (L - 1).bit_length() - 1          # P = 2^h, the largest power of two below L
    P = 1 << h
    Q = L - P
    if inner == "col":
        return (tri(P, oi, oj, inner) + [(oi + P, oi + L, oj, oj + P, h)]
                + tri(Q, oi + P, oj + P, inner))
    return (tri(Q, oi, oj, inner) + [(oi + Q, oi + L, oj, oj + Q, h)]
            + tri(P, oi + Q, oj + Q, inner))

def split(i0, i1, j0, j1, inner):
    # cut the inner side by its binary expansion, largest part first
    if i1 <= i0 or j1 <= j0:
        return []
    n = (i1 - i0) if inner == "row" else (j1 - j0)
    s = i0 if inner == "row" else j0
    out = []
    for e in reversed(range(n.bit_length())):
        if (n >> e) & 1:
            if inner == "row":
                out.append((s, s + (1 << e), j0, j1, e))
            else:
                out.append((i0, i1, s, s + (1 << e), e))
            s += 1 << e
    return out

def shapes(R, C, d, inner):
    ia = min(R, max(0, -d))               # rows above ia keep nothing
    ib = min(R, max(ia, C - d))           # rows from ib on keep everything
    c0 = ia + d
    return (split(ia, ib, 0, c0, inner) + tri(ib - ia, ia, c0, inner)
            + split(ib, R, 0, C, inner))

OTHER = {"row": "col", "col": "row"}

def dyadic_tril(R, C, d, inner, tau, B):
    sh = shapes(R, C, d, inner)
    amax = max(a for (_, _, _, _, a) in sh)
    if B % (1 << amax) != 0:
        raise ValueError("base not a multiple of 2^amax")
    out, o = [], 0
    for (i0, i1, j0, j1, a) in sorted(sh, key=lambda s: -s[4]):   # stable: ties keep order
        base = (B + o) >> a
        if tau == 0:
            out.append((i0, i1, j0, j1, inner, a, base))
        else:
            out.append((j0, j1, i0, i1, OTHER[inner], a, base))
        o += (i1 - i0) * (j1 - j0)
    return out
```

- Each piece has the form of §3.4.1 with inner extent exactly $2^a$. The pieces are disjoint and
  cover exactly $\mathrm{tril}(d)$ of $[R]\times[C]$. The positions are exactly $[B, B + \lvert
  S\rvert)$, $\lvert S\rvert$ the support's size: no gap, injective.
- With $\tau = 1$ the pieces place the transpose at the same positions.
- **What is implemented:** the rule is generated for every admissible $(R, C, d, \mathit{inner},
  \tau)$, but the loader accepts only $d = 0$ and $\tau = 0$ (§3.11). GPT-2 uses
  $(T_{seq}, T_{seq}, 0, \mathit{inner}, 0, B)$ per head, $T_{seq}$ being the number of fed tokens
  (1024 in the run); for $T_{seq} = 2^t$ the pieces are
  $2T_{seq} - 1$ squares, $a_{max} = t - 1$, and the heads go back to back (each triangle has
  $T_{seq}(T_{seq}+1)/2$ positions, a multiple of $T_{seq}/2$). At $T_{seq} = 1024$: 2,047 pieces
  and 524,800 positions per head, $B$ a multiple of 512.
- A template's packed addresses (§3.12.2) use this rule, with $\tau = 0$. Apart from them, a packed
  placement is allowed in three places only: a committed factor (§3.5.4), and the rows and
  the output $\hat Y$ of a supported rounding block (§3.6.2).

### §3.5 Product blocks and their factors

#### §3.5.1 The descriptor

Product block $p = 0,\dots,P-1$ has dimensions $M_p, K_p, N_p \ge 1$ (not necessarily powers of
two), and:

- a **left factor** $X^{(p)}$ ($M_p\times K_p$) and a **right factor** $W^{(p)}$ ($K_p\times N_p$),
  each either **committed** (a placement in $\Theta$ or in $W$, one oracle, declared by the
  factor's tag) or **public** (a rule that derives it from the token list, §3.5.2). Each factor is
  committed or public on its own; a block with two public factors is allowed;
- **the block itself:** a placement of $[M_p]\times[N_p]$ in the column cube with **exactly one
  piece**, covering the whole rectangle (also when a rounding block reads only a support of it).

The same stored matrix may be a factor of several blocks, in either orientation, and may also be
read by ordinary rows, explicit or of a template.

**Inner index.** $\kappa := \max_p\lceil\log K_p\rceil$ ($\kappa := 0$ if $P = 0$), and
$\iota(k) := k$ written as $\kappa$ little-endian bits. $\kappa \le 32$ is checked explicitly.

#### §3.5.2 Public factors: the one-hot rules

The **token list** is the prompt's ids, then the claimed reply's ids. For an $R\times C$ factor,
with parameters `first`, `count`, `stride`:

- `onehot-rows`: `count` $= R$; row $r$ has one entry 1, at column
  $\mathit{stride}\cdot r + \mathrm{id}[\mathit{first} + r]$;
- `onehot-cols`: `count` $= C$; column $c$ has one entry 1, at row
  $\mathit{stride}\cdot c + \mathrm{id}[\mathit{first} + c]$;
- every other entry is 0.

Before the transcript the verifier checks that $\mathit{first} + \mathit{count}$ is at most the
token list's length, that every id it reads is below `stride` when $\mathit{stride} > 0$, and that
every 1 lands inside the factor. The ranges $[\mathit{first}, \mathit{first} + \mathit{count})$ of
all public rules together must cover the whole token list. The embedding lookup is `onehot-rows`
with $\mathit{first} = 0$, $\mathit{stride} = 0$, $C = 50257$; the selected logit is `onehot-cols`
with $\mathit{first} = \mathrm{len(prompt)}$, $\mathit{stride} = V$ (§3.10).

#### §3.5.3 Supports

A **committed** factor may carry a public support. Only the rule $\mathrm{tril}(d) = \{(r, c) : c
\le r + d\}$ is implemented, in the factor's own indices ($(i,k)$ for a left factor, $(k,j)$ for a
right factor). As row intervals: $lo_r = 0$, $hi_r = \min(C, \max(0, r + 1 + d))$.

- The placement is by pieces on the whole rectangle, checked as for an unsupported factor; the
  positions off the support (the **masked positions**) are reserved and read by nothing in the
  block.
- **The factor's value** is $X^{(p)}[i,k] := z[\mathrm{pos}(i,k)]$ on the support, and **0 off
  it**, whatever the oracle holds there. Its claim vector covers the support only (§4.6). The
  support must be in both places: the factor and its claim vector.
- The run's instance uses packed factors (§3.5.4) instead; a supported factor on a whole placement
  is implemented and hashes with its own tags (§4.8).

#### §3.5.4 Packed factors

A committed factor may be placed by `dyadic-tril` (§3.4.2). Its support is then the rule's set, it
carries no separate support field, and its dimensions are the rule's ($R\times C$, or $C\times R$
for $\tau = 1$). Its value is $z[\mathrm{pos}(i,k)]$ on the rule's set and 0 off it; its claim
vector is on the same positions. There is no masked position.

### §3.6 Rounding blocks

#### §3.6.1 Whole rounding blocks

Block $p$'s **rounding rows** are approximate rows
$(g_p\cdot Y^{(p)}_{ij} + \mathit{bias}_j)\cdot 1 \approx \hat Y_{ij}$. A rounding block
descriptor is:
- $p$;
- the rows: a one-piece placement of $[M_p]\times[N_p]$ in the row cube of the approximate
  structure, inside $[0, m)$;
- $g_p = g/D_c$, its numerator $g$ an `i128` with $\lvert g\rvert \le N_X$;
- the bias: none, or a placement of a $1\times N_p$ vector in $\Theta$;
- the output $\hat Y$: a placement of the $M_p\times N_p$ rounded output in $W$.

Rules:
- **(S1)** A product column has a nonzero entry only in $A$, and only in a rounding row. No exact
  row touches a product column.
- **(S2)** Every rounding row has $B_r = e_{c_{one}}$ and nothing else in $B_r$.
- **Rounding rows hold only their descriptor:** the explicit lists and the templates have no entry
  in them, and rounding row ranges of different blocks are disjoint.
- **Exactly one rounding block per product block**, in the order of $p$, covering the block's
  support (the whole rectangle for a block without one).
- **Scales.** A constant scale of a factor may be moved into $g_p$; the bound value is the model's
  constant ($g_p = 1/8$ for $Q K^\top$, $1/2$ for the MLP projection, 1 otherwise).

#### §3.6.2 Supported rounding blocks

A rounding block may carry a support $\mathrm{tril}(d)$ of $[M_p]\times[N_p]$. It then has a row
for $(i,j)$ in the support only; off the support there is no row and no $\hat Y$ value is read.
Its rows and its $\hat Y$ are each placed either

- **packed:** `dyadic-tril` with $(R, C, d, \mathit{inner}, \tau) = (M_p, N_p, d, \mathit{inner},
  0)$, at a base in the row cube of the approximate structure or in $W$; if both are packed they
  have the same $(R, C, d, \mathit{inner})$ and differ only in the base, so their pieces coincide;
- **or whole:** today's one-piece placements; the row indices off the support are zero rows, and
  the $\hat Y$ positions off it are read by no row.

The support is the same in the descriptor, the digest and the verifier's evaluation (§4.7.3): all
three come from the descriptor's parameters.

#### §3.6.3 The product block stays whole

A product block whose rounding block has a support keeps its one piece on $[M_p]\times[N_p]$.
Its entries off the support are product columns that no row reads; Π_prod is unchanged.

### §3.7 The margin block

With $V = 50257$ and $n_{dec}$ decision positions, the margin block adds, for every decision $p$
and every $k \ne y_p$, the bound $z_{p,y_p} - z_{p,k} \ge T - \varepsilon$ to the statement
(§1.2). Its objects:

1. **The logits** $z_{p,k}$, $p < n_{dec}$, $k < V$: the LM head's rounded output at the decision
   positions, in $W$, one piece of the $n_{dec}\times V$ matrix (decision-major: $\mathit{inner} =
   \texttt{col}$, $a = 16$, $\mathrm{pos}(p,k) = (\mathit{base} + p)\cdot 2^{16} + k$).
2. **The selected-logit block** (index $p_{sel}$): $M = 1$, $K = n_{dec}\cdot V$, $N = n_{dec}$;
   its left factor is the logits read as $1\times K$ (one piece per decision); its right factor is
   public, `onehot-cols` from the reply; its rounding block has $g = 1$, no bias, and output $u_p$,
   $p < n_{dec}$, in $W$. So $Y[0, p] = z_{p, y_p}$. It keeps its full support and is neither
   packed nor supported.
3. **The margin values** $v_{p,k}$: $n_{dec}\cdot V$ committed values in $W$, one piece, below
   $n_w^{used}$. No other row and no factor reads them.
4. **The range column** $c_R$: one public column holding $R_w := 2^{b_w-1}/D_x$ ($2^{24}$ at
   $b_w = F_x + 25$), the verifier's own value. No other row reads it.
5. **The threshold** $T$, given as the integer $a_T := T\cdot D_c$.
6. **The margin rows:** $n_{dec}\cdot V$ rows of the **exact** structure, one piece of the
   $n_{dec}\times V$ matrix in the exact row cube (row $(p,k)$). They are zero rows of the explicit
   lists, and no template has a row there.

**The rows.** Row $(p,k)$ of $(A^{ex}, B^{ex}, C^{ex})$ has exactly these entries:

| Matrix | Column | Entry |
|---|---|---|
| $A^{ex}$ | the column of $u_p$ | $+1$ |
| $A^{ex}$ | the column of $z_{p,k}$ | $-1$ |
| $A^{ex}$ | $c_R$ | $-1$ |
| $A^{ex}$ | $c_{one}$ | $-T$ if $k \ne y_p$; no entry if $k = y_p$ |
| $B^{ex}$ | $c_{one}$ | $+1$ |
| $C^{ex}$ | the column of $v_{p,k}$ | $+1$ |

So the row reads, exactly over $Q$:

$$u_p - z_{p,k} - T\cdot[k \ne y_p] - R_w = v_{p,k}.$$

**Why this forces the margin.** The typed encoding stores $v$ in $b_w$ bits with the offset
$2^{b_w-1}$ (§5.1), so every committed value is at least $-R_w$. The row then gives
$u_p - z_{p,k} - T\cdot[k \ne y_p] = v_{p,k} + R_w \ge 0$, and the selected-logit rounding row
gives $u_p \approx z_{p,y_p}$; together, within the accuracy $\varepsilon$, the bound of §1.2.

**What depends on the reply:** only the $n_{dec}$ absent entries on $c_{one}$ in the rows
$(p, y_p)$. The verifier derives them from the hashed reply; no patched matrix is hashed.

**For the run:** $n_{dec} = 512$, so $n_{dec}\cdot V = 25{,}731{,}584$ margin rows and margin
values. The rows and the values are placed token-minor ($\mathit{inner} = \texttt{row}$,
$a = \lceil\log n_{dec}\rceil = 9$); the logits decision-major ($\mathit{inner} = \texttt{col}$,
$a = 16$).

### §3.8 Who builds the instance; public values and the format check

- **The verifier never takes any part of the instance from the prover.** The six matrices, the
  block descriptors and the layout come from the verifier's own build of the circuit for the pinned
  model and shape (the compiler's output for that shape, its per-shape record checked against a
  digest the verifier computed itself, or the generator's description with templates, §3.12).
  $H(\text{instance})$ is computed from the verifier's own build.
- **The token ids.** The prompt's ids are the verifier's input; the reply's ids are the prover's
  claim, of the length the instance fixes (512). Both are bound in item 8 of $H(\text{instance})$.
- **`in` and `out`.** Values the verifier computes are rounded to $D_g$, half to even, from the
  exact rational $D_g\cdot x$. GPT-2's instance has no `in` and an empty `out`: its public columns
  are $c_{one}$ and $c_R$ (the logits are committed, §3.7).
- **The weight commitment `cm`** is pinned with the model (§5.2). The verifier never takes `cm`
  from the prover.
- **The format check.** Before the transcript starts, the verifier checks every public value of
  $z$ and every entry of every public factor: each is $a/D_g$ with $a \in Z$ and
  $\lvert a\rvert \le 2^{24}\cdot D_g$, so its magnitude is at most $R_{pub} = 2^{24}$. The column
  $c_R$ meets it with equality at $b_w = F_x + 25$. The verifier also checks that $c_{one}$ holds
  1 and $c_R$ holds $R_w$, that the prompt ids are its own, and that the reply has the instance's
  length.
- **One encoding of the public values.** The public segments are nonempty, in strictly increasing
  order of first column, disjoint, and inside the public columns; exactly one segment (of length
  1, at $c_{one}$) holds the constant, and exactly one segment of kind `range` (of length 1) is
  $c_R$ when the instance has a margin block.

### §3.9 Instances without weights

An instance with no model parameter uses a fixed dummy weight oracle: $n_\theta^{used} = 4096$
values, all 0, $b_\theta = 8$, $D_\theta = D_x$, $k_\theta = 12$, with its `cm` pinned. Any dummy
must have $b_\theta \le F_\theta + 25$, so that $r_0 = 24$. The run's instance has real weights
and does not use it.

### §3.10 The GPT-2 instance of the run

What the compiler emits, per layer and token, for a 512-token prompt and a 512-token reply (1024 fed tokens, $n_{dec} =
512$):

- **$\Theta$** is the weight store (§5.2): $k_\theta = 27$, $n_\theta^{used} = 124{,}439{,}808$.
  Every $\Theta$ placement addresses a parameter where the weight layout puts it.
- **Weight products:** a product block with the left factor in $W$ token-minor
  ($[0, T_{seq}, 0, K, \texttt{row}, \mu, \mathit{base}]$, $\mu = \lceil\log T_{seq}\rceil$), the
  right factor in $\Theta$ in two pieces, the block token-minor, and a rounding block with the bias
  and $g = D_c$ ($D_c/2$ for the MLP projection).
- **$Q K^\top$:** both factors in $W$, $g = D_c/8$; its rounding block has the support
  $\mathrm{tril}(0)$, with rows and $\hat Y$ packed by `dyadic-tril`$(T_{seq}, T_{seq}, 0,
  \texttt{row}, 0, \cdot)$; the product block stays whole.
- **$A\cdot V$:** the left factor $P_h$ in $W$, packed by `dyadic-tril`$(T_{seq}, T_{seq}, 0,
  \texttt{row}, 0, B)$ (so the masked entries have no position); the right factor $V_h$ in $W$;
  $g = D_c$.
- **Embedding lookup:** `onehot-rows` ($\mathit{first} = 0$, $\mathit{count} = 1024$,
  $\mathit{stride} = 0$, $K = 50257$) times `wte` (transposed pieces); $g = D_c$, no bias, $\hat
  Y$ in $W$. `wpe` is in $\Theta$, read by the first rows of every LayerNorm.
- **LM head:** at the 512 decision positions only (fed positions $511 \dots 1022$; decision $p$
  reads the logits of position $\mathrm{len(prompt)} - 1 + p$), with `wte`ᵀ as right factor and
  $\hat Y$ decision-major (§3.7).
- **Selected logit and margin block:** as §3.7, with $\mathit{first} = 512$, $\mathit{count} =
  512$, $\mathit{stride} = 50257$, $a_T = 2^{52}$.
- **Public:** the segments `one` and `range`; no `in`, no `out`.

**The other rows** come from five gadgets: the softmax with its exponential, LayerNorm, and `Div`,
`Erf` and `Mul`, which together are GELU. Two programs write them, for the same circuit:
- **the compiler** writes them as explicit lists;
- **the generator** (`script.generate`) writes them as 98 templates with an empty remainder, from
  the model's sizes alone. It needs $T_{seq}$ to be a power of two from 2 to 1024.

| Templates | Coordinates | Row kinds | Local entries |
|---|---|---|---|
| Softmax, 12 | head $h$; pair $(T_{seq}, T_{seq}, 0, \texttt{row})$, query $i$ and key $j$ | 12 per kept $(h, i, j)$, 2 per $(h, i)$ | 62 |
| LayerNorm, body, 25 | feature $e \in [768]$, token $t$ | 3 per $(e, t)$, 4 per $t$ | $n_\ell + 24$ |
| LayerNorm, output, 25 | $e \in [768]$, token $t$ (the last one: decision $p$) | 1 | 4 |
| `Div`, 12 | $e \in [3072]$, $t$ | 1 | 3 |
| `Erf`, 12 | $e \in [3072]$, $t$ | 16 | 74 |
| `Mul`, 12 | $e \in [3072]$, $t$ | 1 | 3 |

- $n_\ell$ is the number of terms of the residual stream that the LayerNorm reads: $2 + 2l$ for the
  first one of layer $l = 0, \dots, 11$, $3 + 2l$ for the second, 26 for the last LayerNorm. In all:
  584 row kinds, 1,118 column kinds and 2,754 local entries.
- **Addresses,** with $\mu = \log T_{seq}$ and $\lambda = T_{seq}(T_{seq}+1)/2$: a value or row per
  feature and token is at $(\mathit{base} + e)\cdot 2^\mu + t$; one per token at
  $\mathit{base}\cdot 2^\mu + t$; one per head and query at $(\mathit{base} + h)\cdot 2^\mu + i$; one
  per head and kept pair at $B + \lambda h + \delta(i, j)$, packed. LayerNorm's gain and bias are
  read in $\Theta$ at $\mathit{base} + e$. `wpe` is read with the token strided by 768. The last
  LayerNorm's output rows are at $(\mathit{base} + e)\cdot 2^\nu + p$ with $2^\nu = n_{dec}$, or at
  $B + 768\,p + e$ when $n_{dec}$ is not a power of two. A coordinate of extent 1 is left out.
- **Sizes at 1024 fed tokens:** the templates stand for $8{,}011{,}811{,}840$ entries;
  $m = 1{,}596{,}904{,}448$ and $m_{ex} = 290{,}267{,}648$; the description is 417,928 bytes of
  $H(\text{instance})$'s input (§4.8).
- The two programs' matrices are the same up to a permutation of the rows and of positions in $W$,
  so their instances are two statements with two digests.
- **Proofs with templates have been made with up to 128 fed tokens** (a 64-token prompt and a 64-token
  reply), and none at the size of this section.

That decision $p$ reads the logits of position $\mathrm{len(prompt)} - 1 + p$, and that a
placement in $\Theta$ addresses the parameter the model means, are the compiler's or the generator's
duty; the loader cannot judge them.

### §3.11 Hypotheses checked by `assert_parameters()`

Prover and verifier both run these checks before the transcript starts; a failure refuses the
instance.

**Sizes.**
- $m, m_{ex} \le 2^{32}$, $k \le 32$ (so $n \le 2^{32}$); $s \ge 1$ and both structures fit $2^s$
  rows; $\kappa \le 32$ (explicitly).

**Coefficients.**
- Every numerator of the six matrices (of an explicit entry or of a local entry), every $g$, and
  $D_c$ itself when a rounding block exists, is at most $N_X = 2^{96}$ in magnitude; $F_c \le 103$;
  $\varepsilon > 0$.

**Widths and the round-1 bound.**
- $b_w, b_\theta \le 128$; the oracles' grids, widths and sizes are the instance's.
- $R_w := 2^{b_w-1-F_x}$, $R_\theta := 2^{b_\theta-1-F_\theta}$, $R_0 := \max(1, 2^{24}, R_w,
  R_\theta)$, $r_0 := \log R_0$: require $r_0 \le 58$ (and $r_0 \ge 24$ by construction).
- **(A6^ty)** for every product block: $K_p\cdot R_{X_p}\cdot R_{W_p} \le 2^{58}$, with $R$ the
  oracle's bound for a committed factor (also with a support) and 1 for a one-hot factor.
- A dummy weight oracle has $b_\theta \le F_\theta + 25$ (§3.9).
- Implementation limit: every value of $z$ over $D_g$ fits 127 bits.

**Structure.**
- The two oracle blocks are aligned subcubes inside the cube and disjoint.
- Every product block: nonzero dimensions, one piece covering $[M_p]\times[N_p]$ in the cube;
  product columns disjoint from each other and from both oracle blocks.
- Every placement by pieces: pieces inside the matrix, inner extent at most $2^a$, rectangles that
  partition the matrix, injective, inside its range ($[0, n_\star^{used})$ in an oracle block, on
  the whole rectangle also for a factor with a support; $[0, 2^k)$ in the column cube; $[0, m)$ in
  the approximate row cube).
- Supports: on committed factors only; rule `tril`; $-R \le d \le C$; not the whole rectangle.
- Every packed placement: $R, C \ge 1$ and $-R < d \le C - 2$ (neither empty nor whole); the
  rule's dimensions equal the matrix's; $B$ a multiple of $2^{a_{max}}$; the image $[B, B +
  \lvert S\rvert)$ inside its range (below $n_\star^{used}$ for a factor or a $\hat Y$, below $m$
  for rows); $\tau = 0$ and $d = 0$ (the implemented cases). A packed factor carries no support
  field; a packed placement on a public factor is refused.
- Overlaps: a row range (whole or packed) is disjoint from every other rounding block's rows and
  holds no explicit entry and no template row; product columns as above; in $W$ and $\Theta$ every
  image lies below
  $n_\star^{used}$ of its oracle, and **no disjointness between two placements in $W$ or $\Theta$
  is required** (one block's $\hat Y$ is the next block's factor by design), except for the margin
  block (below).
- Rounding blocks: exactly one per product block, in the order of $p$; whole blocks have a
  one-piece row placement; a supported block's support is in range and not whole; packed rows and
  a packed $\hat Y$ of one block use the same $(R, C, d, \mathit{inner})$; a packed placement on a
  block without a support is refused; the bias is a $1\times N_p$ placement in $\Theta$, $\hat Y$
  an $M_p\times N_p$ placement in $W$.
- Every explicit matrix entry lies inside the cube, on no oracle position at or past
  $n_\star^{used}$, and on no product column (S1).
- Public rules: `count` equals the factor's $R$ (`onehot-rows`) or $C$ (`onehot-cols`), and
  $\mathit{first} + \mathit{count}$ is at most the token list's length; the rules' ranges cover the
  token list (§3.5.2). Public segments as in §3.8.

**The margin block.**
- $R_w \le 2^{24}$, that is $b_w \le F_x + 25$ (implementation limit: $b_w \le 124$).
- $0 < a_T \le N_X$, and $T$ is a multiple of $1/D_x$.
- **$T > \varepsilon$** for the instance's own $\varepsilon$, exactly:
  $a_T\cdot\mathrm{den}(\varepsilon) > \mathrm{num}(\varepsilon)\cdot D_c$.
- Block $p_{sel}$ is a selected-logit block ($1\times n_{dec}V\times n_{dec}$, right factor
  `onehot-cols` with $\mathit{count} = n_{dec}$, $\mathit{stride} = V$), its left factor
  committed in $W$ without a support and not packed, its rounding block unsupported.
- The selected-logit block's rounding block has $g = 1$ (numerator $D_c$) and no bias.
- Its rule reads the token list from $\mathit{first} = \mathrm{len(prompt)}$, and $n_{dec}$ equals
  the reply's length, so decision $p$'s 1 is at row $p\cdot V + y_p$ with $y_p$ the token list's
  entry $\mathrm{len(prompt)} + p$.
- The logits' placement equals the selected-logit block's left factor read as $n_{dec}\times V$;
  the placement of $u$ equals that block's rounding output.
- The three $n_{dec}\times V$ placements (rows, logits, values) are one piece each, injective,
  inside their ranges; the margin values meet no factor's placement and no rounding output; no
  explicit entry lies on a margin value, on $c_R$, or in a margin row; $c_R$ is the one `range`
  segment.
- $\lceil\log(n_{dec}V)\rceil \le \kappa \le 32$ and (A6^ty) for the selected-logit block.

**Templates** (§3.12), after every other check of this list; the products and sums are computed
without wrapping.
- **Form:** every extent is at least 1; a pair has $d = 0$ (the implemented case), a support that is
  not the whole rectangle, and at most $2^{32}$ positions in it; every coordinate an address reads
  exists and occurs once; $i$ and $j$ are not strided; strided coordinates are in increasing order,
  with $\lambda_e \ge 1$; shifts increase and stay below the width; the mode packed needs a pair.
- **Local entries:** at least one per template; their kinds exist; they are strictly increasing by
  (matrix, row kind, column kind), so none occurs twice; $g \ne 0$ and $\lvert g\rvert \le N_X$. A
  template has at most one column kind of space `one`.
- **No carry.** For every address and every value of its strided coordinates, with
  $b := B + \sum_e \lambda_e t_e$:
  - digits: $b < 2^{\text{width}}$, and for every digit $a_l$ the value of its field in $b$ plus
    $N_{a_l}$ is at most 2 to the field's length;
  - packed: $b$ is a multiple of $2^{a_{max}}$ (§3.4.2) and
    $b + \lvert S\rvert \le 2^{\text{width}}$.
- **Injective.** Take the strided coordinates of extent at least 2 by increasing stride. Each stride
  is at least the span of what comes before it. The span starts at $1 + \sum_l 2^{p_l}(N_{a_l} - 1)$
  (packed: $\lvert S\rvert$) and grows by $\lambda_e(N_e - 1)$ with each coordinate.
- **Ranges.** An address's range is the interval from its smallest to its largest value; for an
  address in the mode digits that reads $i$ and $j$, over all of $[R]\times[C]$. A row kind's range
  ends below $m$ (below $m_{ex}$ for an exact kind), a column kind's below $n_\star^{used}$.
- **Rows:** in each structure, the ranges of all row kinds of all templates are disjoint, and none
  contains a rounding row, a margin row, or a row with an entry in the explicit lists.
- **Columns:** in one template, the ranges of the column kinds of one space are disjoint; none of
  space `w` contains a margin value.
- **Two implementation limits,** outside the statement: the number of values of an address's strided
  coordinates, and a bound on the multiplications of §4.7.5 (`docs/FORMAT.md` §14.4).

**Each opening** (checked when its parameters are derived, §5.1.2): $\ell \le 2^{64}$,
$\ell_1 \ge 2$, $\ell_1 \le n_\star$, $r_2 \ge 7$, and every Ligerito block length
$N_i \le 2^{28}$ or ground; then `error_budget()` (Appendix B).

The order of these checks and the loader's checks of the files are in `docs/FORMAT.md` §12, and
§14.3 for templates.

### §3.12 Templates

An instance may give the entries of the six matrices by **templates** instead of listing them. A
template states the rows of one gadget once, for a symbolic element, with the indices it repeats
over and the address of every row and column. **The six matrices are the explicit lists (the
*remainder*, possibly empty) plus the entries of all templates.** The rounding rows and the margin
rows keep their own descriptors (§3.6, §3.7).

- Templates change how the matrices are written, digested and evaluated. The relation (§1.1), the
  messages, the challenges and the error bounds are those of the matrices they stand for.
- An instance without templates is read, digested and proved as the other sections say.
- The file form is in `docs/FORMAT.md` §14.

#### §3.12.1 A template

- **Axes:** a list of extents $N_a \ge 1$. Each axis is a coordinate $t_a \in [N_a]$.
- **Pair:** none, or $(R, C, d, \mathit{inner})$ as in §3.4.2. It adds two coordinates $i \in [R]$
  and $j \in [C]$, and the set $S = \{(i, j) : j \le i + d\}$.
- **Row kinds:** each has a structure (approximate or exact) and an address of width $s$.
- **Column kinds:** each has a space, `w`, `theta` or `one`. A kind of space `w` or `theta` has an
  address of width $k_w$ or $k_\theta$ in that oracle's block. A kind of space `one` has none: it is
  the column $c_{one}$. There is no space for product columns or for other public columns.
- **Local entries:** each has a matrix (`A`, `B` or `C`), a row kind, a column kind and a nonzero
  numerator $g$ over $D_c$.

#### §3.12.2 An address

An address gives a position for every value of its coordinates. It has a base $B$, a list of
**strided** coordinates $e$ with strides $\lambda_e \ge 1$, and one of two modes:

- **digits:** a list of coordinates $a_1, a_2, \dots$ with shifts $0 \le p_1 < p_2 < \dots$ below
  the width. The position is $B + \sum_e \lambda_e t_e + \sum_l 2^{p_l} t_{a_l}$.
- **packed** (only in a template with a pair): the position is
  $B + \sum_e \lambda_e t_e + \delta(i, j)$, where $\delta(i, j)$ is the position that
  `dyadic_tril`$(R, C, d, \mathit{inner}, 0, 0)$ of §3.4.2 gives to $(i, j)$.

A coordinate occurs at most once in an address, and $i$ and $j$ are never strided. The **fields** of
an address in the mode digits are the bit ranges $[0, p_1)$, $[p_1, p_2)$, …, the last one up to the
width; the field that starts at $p_l$ belongs to $a_l$, and $[0, p_1)$ to no coordinate. With no
digit, the whole width is one field of no coordinate. The checks of §3.11 make every coordinate
stay inside its field, so that adding a digit never carries.

#### §3.12.3 What a local entry means

Take a local entry $(M, r, c, g)$. Its index set $I_{rc}$ holds all values of the coordinates that
the address of $r$ or the address of $c$ reads, each coordinate once. If $i$ and $j$ are both among
them, only the pairs of $S$ count; if one of them is alone, it runs over all of $[R]$ or $[C]$. For
each index in $I_{rc}$, the matrix $M$ of $r$'s structure has the entry $g/D_c$

- in the row that $r$'s address gives,
- in the column $c^*_\star\cdot 2^{k_\star}$ + (the position that $c$'s address gives), $\star$ being
  the kind's space, or in the column $c_{one}$.

So one local entry can be a row that reads one value, a sum over an axis or over the keys of a
query, or one value read by many rows.

#### §3.12.4 What the checks give, and what they cannot

- **For a description that passes §3.11,** no two entries, of the same or of different templates or
  of the remainder, fall on the same position of a matrix. No template row is a rounding row or a
  margin row, and no template entry is on a product column or on a margin value. So the sum of
  §4.7.5 is the evaluation of the six matrices, and the structural rules of §3.6.1 and §3.11 hold for
  them.
- **The loader cannot check** that a column kind addresses the tensor the gadget means. That is the
  generator's duty, as the wiring of explicit rows is the compiler's.
- **The verifier never expands a template,** and it generates the pieces of a pair with the code of
  §3.4.2. It takes no part of the description from the prover (§3.8).

---------------------------------------------------------------------------------------------

## §4. Π_IOR v2

All arithmetic after $q$ is fixed is in $F_q$. Notation:
- $g_M(r) := \sum_c \tilde M(r, c)\,\tilde z(c)$ for each of the six matrices.
- For $\beta \in F_q^k$ and $\star \in \{\theta, w\}$: $\beta_\star$ is the low $k_\star$
  coordinates of $\beta$; $\sigma_\star(\beta) := \mathrm{eq}(\beta_{\ge k_\star}, c^*_\star)$;
  $\ell_{pub}(\beta) := \sum_{c \text{ public}} \mathrm{eq}(\beta, c)\,z_c$ (this includes $c_R$).
- For $\rho \in F_q^{k_\star}$ split as $(\rho_{row}, \rho_{slot})$ (the low $r_{1,\star}$
  coordinates, then the rest), the **offset term**
  $$\omega_\star(\rho) := 2^{b_\star-1}\,D_\star^{-1}\sum_{j < c_\star}\mathrm{eq}(\rho_{slot},
  j),$$
  computed by dyadic intervals (§0.2). Here $c_\star$ and $r_{1,\star}$ are the opening's shape
  (§5.1.2) and $D_w := D_x$.

### §4.1 Round 1: commitments and error

1. **Prover message:**
   - `cm`, 32 bytes (`ior/cm_theta`);
   - the Merkle root of the witness oracle $F_w$ (`ior/commitment`);
   - the integer $S := G^2\cdot\lVert E\rVert_2^2$ over the **approximate rows only** (`ior/S`).
     $S$ is an integer because every residual lies in $(1/G)Z$.
2. **Verifier:** checks that the received `cm` equals its pinned `cm`; checks $S \in Z$; sets
   $J := S/G^2$; checks $0 \le J \le \varepsilon^2$ exactly, as rationals.
3. **Challenge** $q \leftarrow P$ (`ior/q`), $P$ the primes in $[2^{127}, 2^{128})$ (§6.3).

`cm`, the root of $F_w$ and $S$ are all absorbed before $q$ is drawn.

### §4.2 Zero-check challenge

The prover's message is empty: zero bytes are absorbed under `ior/zc`. Then $\tau_0, \dots,
\tau_{s-1}$ (`ior/tau/<k>`) and $\lambda$ (`ior/lambda`) are drawn, each an $F_q$ challenge.
$\tau_k$ belongs to bit $k$ of the row index.

### §4.3 First sum-check and batching

**First sum-check**, $s$ variables, degree 4, labels `ior/sc1/<j>`:

$$J \bmod q = \sum_{r\in\{0,1\}^s}\Big[\big(g_A(r)g_B(r) - g_C(r)\big)^2 + \lambda\,\mathrm{eq}(\tau,
r)\,\big(g_{A^{ex}}(r)g_{B^{ex}}(r) - g_{C^{ex}}(r)\big)\Big].$$

It ends with the point $\alpha \in F_q^s$ and the value $c_s$. (The exact term is not zero between
Boolean points; it is a degree-3 term with an `eq` factor.)

**Batching.**
- The prover sends $v_i := g_{M_i}(\alpha)$, $i = 0..5$ (`ior/v`).
- The verifier checks $(v_0 v_1 - v_2)^2 + \lambda\,\mathrm{eq}(\tau,\alpha)\,(v_3 v_4 - v_5) =
  c_s$, with $\mathrm{eq}(\tau,\alpha)$ computed from its own $\tau$ and $\alpha$.
- Challenge $\gamma$ (`ior/gamma`).

### §4.4 Second sum-check and final claims

**Second sum-check**, $k$ variables, degree 2, labels `ior/sc2/<j>`:

$$\sum_i \gamma^i v_i = \sum_c\Big(\sum_i\gamma^i\tilde M_i(\alpha, c)\Big)\,\tilde z(c).$$

It ends with $\beta \in F_q^k$ and $c'_k$.

**Final claims**, one message, label `ior/final`, no challenge:
- $u_i = \tilde M_i(\alpha,\beta)$, $i = 0..5$;
- $u_z = \tilde z(\beta)$;
- $y_\theta$ and $y_w$, where
  $$y_\star := D_\star^{-1}\sum_{x < c_\star\ell_{1,\star}}\big(f^+_\star[x] \bmod q\big)\,
  \mathrm{eq}(\beta_\star, x),$$
  with $f^+_\star$ the oracle's offset values (§5.1.1; $t^+$ for $\theta$). These contain the
  offset $2^{b_\star-1}$; $\omega_\star$ removes it.

**Verifier:**
- evaluates the six $\tilde M_i(\alpha,\beta)$ itself (§4.7) and compares them with the $u_i$;
- checks $c'_k = \big(\sum_i\gamma^i u_i\big)\cdot u_z$;
- computes
  $$c_0 := u_z - \ell_{pub}(\beta) - \sigma_\theta(\beta)\big(y_\theta - \omega_\theta(\beta_\theta)\big)
  - \sigma_w(\beta)\big(y_w - \omega_w(\beta_w)\big).$$

$c_0$ is the product columns' share of $\tilde z(\beta)$: $\sum_p\sum_{i,j} a^{(p)}_i b^{(p)}_j
Y^{(p)}_{ij}$ with the block weights of §4.5. Π_prod proves it.

### §4.5 Π_prod: the product sum-check and the factor values

**Block weights.** For block $p$, whose one piece is $(\dots, \mathit{inner}, a, \mathit{base})$
in the column cube, split $\beta$ into its low $a$ coordinates $\beta_{in}$ and the rest
$\beta_{out}$. If $\mathit{inner} = \texttt{row}$: $a^{(p)}_i := \mathrm{eq}(\beta_{in}, i - i_0)$,
$b^{(p)}_j := \mathrm{eq}(\beta_{out}, \mathit{base} + j - j_0)$. If $\mathit{inner} = \texttt{col}$
the roles of $i$ and $j$ are exchanged.

**Product sum-check**, $\kappa$ variables, degree 2, labels `prod/sc/<j>`:
- claim: $c_0 = \sum_{x\in\{0,1\}^\kappa}\sum_p A_p(x)\,B_p(x)$, with
  $A_p(x) := \sum_{k<K_p}\mathrm{eq}(x, \iota(k))\,(a^{(p)\top}X^{(p)})_k$ and
  $B_p(x) := \sum_{k<K_p}\mathrm{eq}(x,\iota(k))\,(W^{(p)}b^{(p)})_k$, the factors read with zeros
  off their supports and reduced mod $q$;
- output: $\varrho \in F_q^\kappa$ and $c_\kappa$; let $e^{(p)}_k := \mathrm{eq}(\varrho, k)$,
  $k < K_p$;
- order: `prod/sc/0` follows `ior/final` with no challenge in between.

**Factor values**, one message, `prod/factors`. For $p = 0, 1, \dots$, left before right:
$\hat a_p := a^{(p)\top}X^{(p)}e^{(p)}$ if the left factor is committed;
$\hat b_p := e^{(p)\top}W^{(p)}b^{(p)}$ if the right factor is committed. The verifier computes the
public ones itself (for a one-hot factor, one term per 1) and checks
$c_\kappa = \sum_p\hat a_p\hat b_p$.

**With no committed factor, or $P = 0$.** `prod/factors` is absorbed as zero bytes before the
first $\varphi$. With $P = 0$, $\kappa = 0$: the product sum-check has no round and its check is
$c_0 = 0$; the batching, both claim reductions and both openings run as for $P \ge 1$.

### §4.6 Claim lists, batching, claim reductions

**Claim lists.** For each oracle $\star$, a list $L_\star$ of **linear claims** on the block values
$z^\star$, $z^\star[x] := z_{c^*_\star n_\star + x}$:
1. first $\big(\mathrm{eq}(\beta_\star,\cdot),\ y_\star - \omega_\star(\beta_\star)\big)$;
2. then, for $p$ increasing and left before right, for every committed factor read from $\star$:
   - left factor: $(v^{X,p}, \hat a_p)$ with $v^{X,p}[\mathrm{pos}(i,k)] := a^{(p)}_i e^{(p)}_k$ for
     $(i,k)$ in the factor's support (its whole rectangle without one), and 0 at every other
     position of the block, masked positions included;
   - right factor: $(v^{W,p}, \hat b_p)$ with $v^{W,p}[\mathrm{pos}(k,j)] := e^{(p)}_k b^{(p)}_j$,
     likewise.

These are not evaluation claims; a factor claim is never replaced by an evaluation of the oracle's
MLE at a point.

**Batching: independent coefficients.** Challenges `prod/phi/theta/<c>` for $c < \lvert
L_\theta\rvert$, then `prod/phi/w/<c>` for $c < \lvert L_w\rvert$, each an $F_q$ element
$\lambda_{\star,c}$. Set $V_\star := \sum_c\lambda_{\star,c}v^{\star,c}$ and $e^\star_0 :=
\sum_c\lambda_{\star,c}\alpha^{\star,c}$ ($\alpha^{\star,c}$ the claimed values). Powers of one
challenge are not used.

**Claim reduction on $\theta$**, $k_\theta$ variables, degree 2, labels `red/theta/sc/<j>`:
- claim $e^\theta_0 = \sum_{x\in\{0,1\}^{k_\theta}}\tilde z^\theta(x)\,\tilde V_\theta(x)$; it ends
  with $\varrho^\theta$ and $e^\theta$;
- the prover sends $y'_\theta := D_\theta^{-1}\sum_{x < c_\theta\ell_{1,\theta}}(t^+[x] \bmod
  q)\,\mathrm{eq}(\varrho^\theta, x)$ (`red/theta/y`, no challenge);
- the verifier checks $e^\theta = \tilde V_\theta(\varrho^\theta)\cdot\big(y'_\theta -
  \omega_\theta(\varrho^\theta)\big)$, computing
  $\tilde V_\theta(\varrho^\theta) = \lambda_{\theta,0}\,\mathrm{eq}(\beta_\theta,\varrho^\theta) +
  \sum_{c\ge1}\lambda_{\theta,c}\tilde v^{\theta,c}(\varrho^\theta)$ itself.

**Claim reduction on $w$:** the same, with `red/w/sc/<j>`, `red/w/y`, $y'_w$ (with $f^+$), and the
check $e^w = \tilde V_w(\varrho^w)\cdot(y'_w - \omega_w(\varrho^w))$.

**The verifier's $\tilde v^{\star,c}(\varrho)$.** It is a sum over the factor's pieces. For a
piece with factors $\alpha(r), \gamma(c)$ at $u = \varrho$ (§3.4.1), and weights $x_r, y_c$
($x = a^{(p)}, y = e^{(p)}$ for a left factor; $x = e^{(p)}, y = b^{(p)}$ for a right one):
- **full support:** the piece contributes $\big(\sum_r x_r\alpha(r)\big)\big(\sum_c
  y_c\gamma(c)\big)$;
- **a `tril` support on a whole placement:** with $\Gamma(m) := \sum_{c\in[j_0,m)} y_c\gamma(c)$
  for $m \in [j_0, j_1]$ and the clamp $\mathrm{cl}(m) := \min(\max(m, j_0), j_1)$, the piece
  contributes $\sum_{r\in[i_0,i_1)} x_r\alpha(r)\big(\Gamma(\mathrm{cl}(hi_r)) -
  \Gamma(\mathrm{cl}(lo_r))\big)$;
- **a packed factor:** the sum over the rule's pieces $t$ of $\big(\sum_{i\in I_t}
  x_i\alpha_t(i)\big)\big(\sum_{j\in J_t} y_j\gamma_t(j)\big)$, the pieces generated by §3.4.2.

No term is $M_p K_p$.

### §4.7 The verifier's evaluation of the six matrices

$\tilde M_i(\alpha,\beta)$ is the sum of the explicit lists' part, of every template's part and of
every block's part.

#### §4.7.1 The explicit lists

$\tilde M_i(\alpha,\beta) \mathrel{+}= D_c^{-1}\sum_{(r, c, a)\in M_i} a\cdot\mathrm{eq}(\alpha,
r)\,\mathrm{eq}(\beta, c)$, with $\alpha \in F_q^s$ the row point (both structures padded to $2^s$
rows) and $\beta \in F_q^k$.

#### §4.7.2 Whole rounding blocks

For a rounding block without a support, write $\mathrm{eq}(\alpha, \mathrm{row}(i,j)) =
\rho_i\rho'_j$ (its row piece) and $\mathrm{eq}(\beta, \pi(i,j)) = a_i b_j$ (the product block's
piece, the block weights of §4.5):

- $\tilde A \mathrel{+}= g_p\big(\sum_i\rho_i a_i\big)\big(\sum_j\rho'_j b_j\big) +
  \sigma_\theta(\beta)\big(\sum_i\rho_i\big)\tilde v_{bias}(\beta_\theta)$, with
  $v_{bias}[\mathrm{pos}(0,j)] = \rho'_j$;
- $\tilde B \mathrel{+}= \mathrm{eq}(\beta, c_{one})\big(\sum_i\rho_i\big)\big(\sum_j\rho'_j\big)$;
- $\tilde C \mathrel{+}= \sigma_w(\beta)\,\tilde v_{out}(\beta_w)$, with
  $v_{out}[\mathrm{pos}(i,j)] = \rho_i\rho'_j$.

$\tilde v_{bias}$ and $\tilde v_{out}$ are evaluated per piece as in §4.6. One sum over $i$ and one
over $j$ per piece.

#### §4.7.3 Supported rounding blocks

Over the block's cells $t$ with rectangle $I_t\times J_t$ (for packed placements, the pieces the
verifier generates from the rule; a whole placement's factors restricted to each cell):
$\alpha^\psi_t, \gamma^\psi_t$ are the factors of the rows' placement at $u = \alpha$;
$\alpha^\phi_t, \gamma^\phi_t$ those of $\hat Y$'s placement at $u = \beta_w$; $a_i, b_j$ the block
weights at $\beta$; $e_j := \mathrm{eq}(\beta_\theta, \vartheta_p(j))$ for the bias. The block
contributes:

$$\begin{aligned}
\tilde A,\ \text{product columns:}&\quad g_p\sum_t\Big(\sum_i\alpha^\psi_t(i)a_i\Big)\Big(\sum_j\gamma^\psi_t(j)b_j\Big)\\
\tilde A,\ \text{bias columns:}&\quad \sigma_\theta(\beta)\sum_t\Big(\sum_i\alpha^\psi_t(i)\Big)\Big(\sum_j\gamma^\psi_t(j)e_j\Big)\\
\tilde B:&\quad \mathrm{eq}(\beta, c_{one})\sum_t\Big(\sum_i\alpha^\psi_t(i)\Big)\Big(\sum_j\gamma^\psi_t(j)\Big)\\
\tilde C:&\quad \sigma_w(\beta)\sum_t\Big(\sum_i\alpha^\psi_t(i)\alpha^\phi_t(i)\Big)\Big(\sum_j\gamma^\psi_t(j)\gamma^\phi_t(j)\Big)
\end{aligned}$$

All sums run over $i\in I_t$, $j\in J_t$. The product block's one piece is separable on every
sub-rectangle, so the cells serve it too. The rows evaluated are exactly the rows the descriptor
declares and the digest binds.

#### §4.7.4 The margin block

The verifier does not expand the block. For a one-piece placement of $[n_{dec}]\times[V]$ in a
cube, at a point $\xi$ of that cube, with parameters $\mathit{inner}, a, \mathit{base}$ and
$\xi_{in}, \xi_{out}$ the low $a$ coordinates and the rest:

$$\mathit{inner}=\texttt{col}:\ E1_p(\xi) := \mathrm{eq}(\xi_{out}, \mathit{base} + p),\ E2_k(\xi)
:= \mathrm{eq}(\xi_{in}, k);\qquad \mathit{inner}=\texttt{row}:\ E1_p(\xi) := \mathrm{eq}(\xi_{in},
p),\ E2_k(\xi) := \mathrm{eq}(\xi_{out}, \mathit{base} + k).$$

Write $r_p := E1_p(\alpha)$ and $s_k := E2_k(\alpha)$ for the row piece; $E1^z, E2^z$ for the
logits' piece and $E1^v, E2^v$ for the margin values' piece, at $\beta_w$; $\mathrm{pos}_u(p)$
for the position of $u_p$ in $W$. Then

$$\begin{aligned}
\Xi_1 &:= \Big(\sum_p r_p\Big)\Big(\sum_{k<V}s_k\Big), &
\Xi_u &:= \sigma_w(\beta)\Big(\sum_p r_p\,\mathrm{eq}(\beta_w, \mathrm{pos}_u(p))\Big)\Big(\sum_{k<V}s_k\Big),\\
\Xi_z &:= \sigma_w(\beta)\Big(\sum_p r_p E1^z_p\Big)\Big(\sum_{k<V}s_k E2^z_k\Big), &
\Xi_v &:= \sigma_w(\beta)\Big(\sum_p r_p E1^v_p\Big)\Big(\sum_{k<V}s_k E2^v_k\Big),\\
\Pi_y &:= \sum_p r_p\,s_{y_p},
\end{aligned}$$

and, with $T$ mapped into $F_q$ as $a_T D_c^{-1}$:

$$\tilde A^{ex} \mathrel{+}= \Xi_u - \Xi_z - \mathrm{eq}(\beta, c_R)\,\Xi_1 - T\,\mathrm{eq}(\beta,
c_{one})\,(\Xi_1 - \Pi_y),\qquad \tilde B^{ex} \mathrel{+}= \mathrm{eq}(\beta, c_{one})\,\Xi_1,
\qquad \tilde C^{ex} \mathrel{+}= \Xi_v.$$

The reply $y$ comes from the statement, which item 8 of $H(\text{instance})$ binds. The cost is
$O(n_{dec} + V)$ values of `eq`; the three pieces may have different $a$.

#### §4.7.5 Templates

For every local entry $(M, r, c, g)$ of every template (§3.12), the matrix $M$ of $r$'s structure
gets

$$\tilde M(\alpha,\beta) \mathrel{+}= g\,D_c^{-1}\cdot \mathrm{sel}_c(\beta)\cdot S_{rc},\qquad
S_{rc} := \sum_{t\in I_{rc}} \mathrm{eq}\big(\alpha, \mathrm{row}_r(t)\big)\,
\mathrm{eq}\big(\beta_\star, \mathrm{col}_c(t)\big),$$

with $\mathrm{row}_r(t)$ and $\mathrm{col}_c(t)$ the positions that the two addresses give, and
$\mathrm{sel}_c(\beta) = \sigma_w(\beta)$ or $\sigma_\theta(\beta)$ by $c$'s space. For the space
`one`, $\mathrm{sel}_c(\beta) = \mathrm{eq}(\beta, c_{one})$ and the second factor under the sum is
absent. $S_{rc}$ is computed once per pair $(r, c)$.

**The two sums in one variable.** Arithmetic is in $F_q$, and `u[b]` belongs to bit `b`. This code
defines the values; an implementation may compute them in another way.

```python
def chi(u, bit):
    return u if bit else 1 - u

def eq_int(u, x):                 # eq(u, x) for 0 <= x < 2^len(u)
    r = 1
    for b in range(len(u)):
        r = r * chi(u[b], (x >> b) & 1)
    return r

def prefix(u, n):                 # sum of eq(u, x) over 0 <= x < n; 0 <= n <= 2^len(u)
    w = len(u)
    if n == 1 << w:
        return 1
    acc, s = 0, 1
    for b in reversed(range(w)):
        nb = (n >> b) & 1
        if nb:
            acc = acc + (1 - u[b]) * s
        s = s * chi(u[b], nb)
    return acc

def shift_diag(u, v, R, C, N):    # sum over e < N of eq(u, R + e) * eq(v, C + e)
    if N == 0:                    # requires R + N <= 2^len(u), C + N <= 2^len(v)
        return 0
    W, n = max(len(u), len(v)), N - 1
    state = {(0, 0, 1): 1}        # (carry of R+e, carry of C+e, [e <= n so far])
    for b in range(W):
        ub = u[b] if b < len(u) else 0
        vb = v[b] if b < len(v) else 0
        Rb, Cb, nb = (R >> b) & 1, (C >> b) & 1, (n >> b) & 1
        new = {}
        for (c1, c2, f), val in state.items():
            for e in (0, 1):
                s1, s2 = Rb + e + c1, Cb + e + c2
                g = chi(ub, s1 & 1) * chi(vb, s2 & 1)
                f2 = 1 if e < nb else (f if e == nb else 0)
                key = (s1 >> 1, s2 >> 1, f2)
                new[key] = new.get(key, 0) + val * g
        state = new
    return state.get((0, 0, 1), 0)
```

The sum of $\mathrm{eq}(u, \cdot)$ over $[x, x + N)$ is `prefix(u, x + N) - prefix(u, x)`.

**One pair $(r, c)$ with no packed address, and not both of $i$, $j$ read.** Loop over the values of
the coordinates that are strided in either address. For each value, let $b$ be an address's base
plus its strided part, cut into the address's fields. $S_{rc}$ is the sum, over the loop, of the
product of these factors:

- a field that belongs to no coordinate: `eq_int`(the point on that field, the field's value in $b$);
- a field whose coordinate is in the loop: the same, at the field's value plus the coordinate's
  value;
- a coordinate that is a digit of both addresses and not in the loop: `shift_diag`(the row point and
  the column point on its two fields, the two field values, its extent);
- a coordinate that is a digit of one address only, and not in the loop: the sum of $\mathrm{eq}$
  over
  $[x, x + N)$ on its field, $x$ being the field's value and $N$ the extent.

A kind of space `one` has no address and gives no factor.

**The other pairs.** With the same loop, and $b_r$, $b_c$ the two bases plus strided parts:

- **both addresses packed:** `shift_diag`$(\alpha, \beta_\star, b_r, b_c, \lvert S\rvert)$;
- **a packed row and the space `one`:** the sum of $\mathrm{eq}(\alpha, \cdot)$ over
  $[b_r, b_r + \lvert S\rvert)$;
- **otherwise, with $i$ and $j$ both read:** the sum over the pieces that
  `shapes`$(R, C, d, \mathit{inner})$ gives (§3.4.2). The offset $o$ of a piece
  $(i_0, i_1, j_0, j_1, a)$ is the value of the running sum `o` in `dyadic_tril` when it reaches
  that piece. On a piece, use the rule above with the coordinates
  $i' = i - i_0$ and $j' = j - j_0$, of extents $i_1 - i_0$ and $j_1 - j_0$:
  - a packed address becomes an address in the mode digits with $o$ added to its base and the digits
    $(i', 0), (j', a)$ for $\mathit{inner} = \texttt{row}$, or $(j', 0), (i', a)$ for
    $\mathit{inner} = \texttt{col}$; when $a = 0$ the first of the two has extent 1 and is left out;
  - an address in the mode digits with $i$ at the shift $p$ has $2^p i_0$ added to its base, and with
    $j$ at the shift $p'$, $2^{p'} j_0$.

`prefix` costs at most $2w$ multiplications for a point of $w$ coordinates and `shift_diag` at most
$20W$, for any bases and extents, so nothing here needs an alignment or a padding. For GPT-2 with
1024 fed tokens the templates take about $1.5\cdot10^8$ multiplications in $F_q$ (a count, not a
timing).

### §4.8 The digest $H(\text{instance})$

$H(\text{instance}) := \mathrm{SHA256}\big(F(\texttt{instance-v2})\,\|\,F(\text{item }1)\,\|\,
\dots\big)$, where $F(x)$ is $x$'s length as a `u64` little-endian followed by $x$. Each item is a
concatenation of framed fields; every variable-length list starts with its count; integers are
`u64`, `g` and $a_T$ are `i128`, $d$ is `i64`, strings are their UTF-8 bytes. The items, in order:

1. **The six matrices:** six 32-byte digests, in the order `A`, `B`, `C`, `Aex`, `Bex`, `Cex`,
   each $\mathrm{SHA256}(F(\texttt{matrix-v2})\,F(\text{label})\,F(\text{rows})\,F(2^k)\,
   F(\text{nnz})\,F(\text{entries}))$, rows being the structure's unpadded row count and each
   entry `row u64 ‖ col u64 ‖ numerator i128`, in canonical order (rows in order, columns
   increasing, duplicates summed, zeros dropped). The two structures' row counts determine every
   row's class. With templates, the entries are those of the explicit lists only (possibly none),
   and the row counts are those of the whole structures.

   **1b. The templates**, only when the instance has them: `templates-v1`, the number of templates,
   then per template
   - the number of axes and their extents;
   - 0 without a pair, or 1 and $R, C, d\ (\texttt{i64}), \mathit{inner}$ (0 = row, 1 = col);
   - the number of row kinds, and per kind its structure (0 approximate, 1 exact) and its address;
   - the number of column kinds, and per kind `w`, `theta` or `one`, then for the first two its
     address;
   - the number of local entries, and per entry its matrix (0 = `A`, 1 = `B`, 2 = `C`), its row kind
     and its column kind (their positions in the two lists, from 0), and $g$ as `i128`.

   An address is its mode (0 digits, 1 packed), $B$, the number of strided coordinates and per
   coordinate its number and $\lambda_e$, then, in the mode digits only, the number of digits and per
   digit its coordinate's number and shift. With $n$ axes, the axes are the coordinates
   $0, \dots, n - 1$, $i$ is $n$ and $j$ is $n + 1$.
2. **Blocks with a public matrix:** the count 0 (the implementation has none).
3. **The product blocks**, sorted by $p$: the count, then per block $M_p, K_p, N_p$, the left
   factor, the right factor, the block's placement. A factor is:
   - `theta` or `w`, then its placement (the number of pieces, then per piece $i_0, i_1, j_0,
     j_1, \mathit{inner}$ (0 = row, 1 = col), $a$, $\mathit{base}$);
   - `theta-supp` or `w-supp`, its placement, `tril`, $d$ as `i64`;
   - `theta-packed` or `w-packed`, `dyadic-tril`, then $R, C, d\ (\texttt{i64}), \mathit{inner},
     \tau, B$;
   - `public`, the rule's name (`onehot-rows` or `onehot-cols`), `first`, `count`, `stride`.
4. **The rounding blocks:** the count, then per block either
   - $p$, the row placement, $g$ as `i128`, a flag (0 none, 1 a bias) and the bias placement, the
     $\hat Y$ placement; or
   - for a supported block: `rounding-supp`, $p$, `tril`, $d$ as `i64`, the row placement, $g$,
     the bias flag and placement, the $\hat Y$ placement, each of the two placements written as a
     kind and its fields: `pieces` and a placement, or `dyadic-tril` and its six parameters.

   **4b. The margin block**, only when the instance has one: `margin-range-v1`, $n_{dec}$, $V$,
   $p_{sel}$, $a_T$ as `i128`, the row piece, the logits' piece, the placement of $u$, the margin
   values' piece (each piece written as a one-piece placement), $c_R$, and $R_w$'s numerator over
   $D_g$ as `i128`.
5. $\kappa$.
6. **The layouts:** $k, c^*_\theta, k_\theta, n_\theta^{used}, c^*_w, k_w, n_w^{used}, c_{one}$.
7. $F_x, F_\theta, F_c$ (the grids by their exponents), $b_w$, $b_\theta$, then $\varepsilon$'s
   numerator and denominator in lowest terms, each in the integer encoding of §0.3.
8. **Public values and token ids:** the number of public segments; per segment its kind (`one`,
   `in`, `out`, `range`), first column, length and values (`i128` numerators over $D_g$); then the
   prompt's ids (a count, then `u64` each), then the claimed reply's ids likewise.
9. `cm`.

**Injectivity.** Every field is framed and every list counted, and the new items are told from the
old by their first field (`rounding-supp` is 13 bytes, against the 8-byte $p$; `templates-v1` is 12
bytes, against the 8-byte count of item 2). The encoding is injective, which the compiler theorem
(§2.4) needs. An instance and the same pass with another form (whole against packed placements, a
support against exact rows, templates against explicit lists) are different statements with
different digests. The byte-for-byte rules are in `docs/FORMAT.md` §11, and §14.2 for item 1b.

### §4.9 The honest prover

- **Aborts** (the prover writes no proof): a committed value outside its width; a nonzero value in
  an empty slot (§5.1.2); a nonzero integer residual on an exact row (it names the first one).
- **Refusal of a reply:** if some committed margin $z_{p,y_p} - z_{p,k}$, $k \ne y_p$, is below
  $T$, the honest prover refuses the reply ($v_{p,k}$ would be below the width). A committed margin
  exactly $T$ is accepted.
- **Margin block values:** $u_p := z_{p,y_p}$ (the selected-logit rounding row has residual 0) and
  $v_{p,k} := u_p - z_{p,k} - T[k\ne y_p] - R_w$ ($v_{p,y_p} = -R_w$, that is $f^+ = 0$). The
  margin rows add nothing to $\lVert E\rVert_2$.
- **Supports and packed placements:** the prover computes $A_p$, $\hat a_p$, $Y^{(p)}$, $E$, $S$,
  the rounded outputs and the tables $V_\star$ from the supported factors, never reading a masked
  position; for a supported rounding block, $E$ and $S$ sum over the kept rows only. The product
  block $Q K^\top$ is computed on its whole rectangle.
- **The honest side is reported, not checked:** whether $\lVert E\rVert_2 \le \varepsilon$ is
  decided by the verifier's check of §4.1.

---------------------------------------------------------------------------------------------

## §5. BitZ, the commitment, as part of the protocol

Both oracles, $\theta$ and $w$, are committed and opened with the same typed encoding and the same
BitZ opening [BitZ], each with its own parameters. Everything after the tensor split (§5.3) is
BitZ's protocol: Round 1 moves the claim to a small prime, Round 2 sends column sums, GKR proves
grand products in the exponent [BitZ, Construction 6.2], and a preliminary sum-check, the ring
switch [DP24] and Ligerito [Lig] prove the remaining linear claim on the packed bits.

### §5.1 The typed encoding

#### §5.1.1 Values

| Oracle | Width | Grid | Values | Used positions |
|---|---|---|---|---|
| $\theta$ | $b_\theta$ | $D_\theta$ | $t[x]\in[-2^{b_\theta-1},2^{b_\theta-1})$, weight $\theta[x] = t[x]/D_\theta$ | $x < n_\theta^{used}$ |
| $w$ | $b_w$ | $D_x$ | $f[x]\in[-2^{b_w-1},2^{b_w-1})$, value $w[x] = f[x]/D_x$ | $x < n_w^{used}$ |

Each value is committed as $f^+ := f + 2^{b-1} \in [0, 2^b)$ (likewise $t^+$). At the unused
positions of used slots, $[n^{used}, c\,\ell_1)$, $f = 0$, so $f^+ = 2^{b-1}$.

#### §5.1.2 Shape, slots and the bit matrix

**Shape**, from $b$, $n^{used}$ and $\theta_{split}$:
1. $L_0 := \lceil\log(n^{used}\cdot b)\rceil$;
2. $r_1 := \lceil\theta_{split}L_0\rceil - 1$, $\ell_1 := 2^{r_1}$; require $r_1 \ge 1$ and
   $\ell_1 \le n_\star$;
3. $c := \lceil n^{used}/\ell_1\rceil$, the number of **used slots**;
4. $r_2 := \max(7, \lceil\log(c\cdot b)\rceil)$, $\ell_2 := 2^{r_2}$;
5. $L := r_1 + r_2$, $\ell := 2^L$; $n' := L - 7$; $a := 128 - r_1$; Round-1 grinding
   $\gamma_1 := \max(0, r_1 - 18)$ bits.

**Slots.** An index $x \in [0, n_\star)$ is split as $x = \mathit{row} + \ell_1 j$:
$\mathit{row} = x \bmod \ell_1$ (the **low** $r_1$ bits) and $j = x \gg r_1$ (the slot). Slots
$j < c$ are used; slots $j \ge c$ are empty.

**Bits.** $H \in \{0,1\}^{\ell_1\times\ell_2}$ with $H[\mathit{row}][j\cdot b + t] :=$ bit $t$ of
$f^+[\mathit{row} + \ell_1 j]$ for $j < c$, $t < b$ (bit 0 least significant), and
$H[\mathit{row}][\mathit{col}] := 0$ for $\mathit{col} \ge c\,b$. The vector $g \in \{0,1\}^\ell$
is $g[\mathit{row}\cdot\ell_2 + \mathit{col}] := H[\mathit{row}][\mathit{col}]$.

**Empty slots hold zero.** A value in an empty slot is encoded by no bit, so it is 0 in the
assignment. The assignment of the block is $z_{c^*_\star n_\star + x} = (f^+[x] - 2^{b-1})/D_\star$
for $x < c\,\ell_1$ and $0$ for $x \ge c\,\ell_1$.

#### §5.1.3 Packing and the level-0 matrix

- **Packing.** $t' := \mathrm{Pack}(g) \in K^{2^{n'}}$, $t'[j] := \sum_{v<128} g[128j + v]\,x^v$:
  128 consecutive bits read as one `u128`. The packed variables are the low 7 bits of a position.
- **Level-0 matrix.** With Ligerito's level-0 shape $(c_0, k_0)$, $c_0 + k_0 = n'$:
  $M_0 := \mathrm{Mat}_{c_0}(t') \in K^{2^{k_0}\times 2^{c_0}}$, and every column is encoded,
  $U_0[\cdot, x] := \mathrm{Enc}_0(M_0[\cdot, x]) \in K^{N_0}$, $N_0 = 4\cdot 2^{k_0}$. The oracle
  is $F := U_0$, an $N_0\times 2^{c_0}$ matrix.

#### §5.1.4 Reed–Solomon codes and the commitment

- $\mathrm{Enc}_i : K^{2^{k_i}}\to K^{N_i}$ evaluates the polynomial whose coefficients in the
  novel polynomial basis of the additive NTT are the message, on the $\mathbb F_2$-linear subspace
  $L_i = \{\texttt{u128 values} < N_i\}$ (basis $v_l = x^l$); the $s$-th domain point is $t_s = s$.
  The same convention holds at every level.
- The verifier's generator rows are $g_{i,s} = (1, \hat W_0(t_s))\otimes\dots\otimes(1,
  \hat W_{k_i-1}(t_s))$, with $\hat W_j$ the normalized subspace vanishing polynomials
  [Lig, §6.6], so that $\mathrm{Enc}_i(f)[s] = \langle g_{i,s}, f\rangle$.
- **Commitment:** the Merkle root of $F$ with **one leaf per row** $s \in [0, N_0)$, the leaf
  hashing the $2^{c_0}$ elements $U_0[s, 0..2^{c_0})$ (§6.5).

### §5.2 The two oracles, and the weight commitment `cm`

- **The witness oracle $w$** is committed per run; its root is the message `ior/commitment`
  (§4.1).
- **The weight oracle $\theta$** is committed once per model. Its root is `cm`.

**Computing `cm` from the published weights.**
1. Every parameter of the pinned model is rounded to $t = \mathrm{round}(D_\theta\cdot w)$, half to
   even, with $D_\theta = 2^{32}$, and placed by the weight layout below. $t^+ := t +
   2^{b_\theta-1}$, and every position in $[n_\theta^{used}, c_\theta\ell_{1,\theta})$ holds $t = 0$,
   that is $t^+ = 2^{b_\theta-1}$.
2. $H_\theta$, $g_\theta$, the packed vector and the level-0 matrix are built with the weight
   opening's parameters (§5.10), and encoded.
3. `cm` := the Merkle root of that level-0 oracle $F_\theta$.

**The weight layout.** $\theta$ holds all 124,439,808 parameters of GPT-2 small (the 12
`attn.bias` buffers are not parameters): `wte` (once), `wpe` (all 1024 rows), and per layer the four
matrices, their biases and both LayerNorms' gains and biases, then `ln_f`.
- **Matrices** are stored once each, in the orientation (768-dimension index, other index), in two
  pieces along the 768 dimension ($512 + 256$, $a = 9$ and $a = 8$); a factor that needs the other
  orientation reads the same pieces with $\mathit{inner}$ exchanged. For the square attention
  `c_proj`, the inner index is the stored first index (the input index), as for `c_attn` and
  `c_fc`.
- **Order:** every $a = 9$ piece in model order (`wte`, then layers 0 to 11, within a layer
  `c_attn`, `c_proj`, `c_fc`, MLP `c_proj`); then every $a = 8$ piece in the same order; then the
  vectors and `wpe`, row-major, in model order (`wpe`; per layer `ln_1` gain and bias, `c_attn`
  bias, `c_proj` bias, `ln_2` gain and bias, `c_fc` bias, MLP `c_proj` bias; `ln_f` gain and bias).
  So $n_\theta^{used} = 124{,}439{,}808$ and $k_\theta = 27$.
- The rule is written next to `cm` in its pin record, in words and as an explicit table of pieces
  per matrix (`docs/FORMAT.md` §8). The model file the compiler reads and the weights behind `cm`
  are produced from the published release by pinned tools.

The weights that `cm` denotes depend on $b_\theta$, $D_\theta$, the slot shape, the code, the
packing and the layout; all of them are bound with `cm` ($H(\text{instance})$ items 6, 7, 9 and
`serialize(params)`). Anyone can recompute `cm` from the published weights; this is the case the
public-model bound of §2.1 covers. At level 0 the weight opening opens rows of the stored $F_\theta$
against `cm`.

### §5.3 Input of an opening, and the tensor split

The openings run **weights first, then the witness**. Opening $\star$'s input is
$(q, \mu_\star, \rho)$ with $\mu_\star := y'_\star$ and $\rho := \varrho^\star \in F_q^{k_\star}$ from
§4.6; neither is sent. The verifier checks $q \in P$ (it re-tests primality), $\mu_\star < q$ and
$\rho$ canonical of length $k_\star$.

**Tensor split.** Split $\rho = (\rho_{row}, \rho_{slot})$: the low $r_1$ coordinates, then the
remaining $k_\star - r_1$. Over $F_q$:
- $u1[\mathit{row}] := \mathrm{eq}(\rho_{row}, \mathit{row})$ for $\mathit{row} < \ell_1$;
- $u2[\mathit{col}] := \mathrm{eq}(\rho_{slot}, j)\cdot D_\star^{-1}\cdot 2^t$ for $\mathit{col} =
  j\cdot b + t$, $j < c$, $t < b$; $u2[\mathit{col}] := 0$ for $\mathit{col} \ge c\,b$.

**Claim:** $\mu_\star = \sum_{\mathit{row},\mathit{col}} u1[\mathit{row}]\,u2[\mathit{col}]\,
H[\mathit{row}][\mathit{col}] \pmod q$.

### §5.4 Round 1: move to a small prime

- **Prover** sends the integer $\mu' := \sum_{\mathit{row},\mathit{col}}\mathrm{lift}_q(u1[\mathit{row}])
  \cdot\mathrm{lift}_q(u2[\mathit{col}])\cdot H[\mathit{row}][\mathit{col}]$ (`bitz/mu_prime`).
- **Verifier:** $N_R :=$ the largest $\mathrm{lift}_q$ over all entries of $u1$ and $u2$; checks
  $0 \le \mu' \le \ell\cdot N_R^2$ and $\mu' \equiv \mu_\star \pmod q$.
- **Grinding:** $\gamma_1 = \max(0, r_1 - 18)$ bits (§6.4), on the label `bitz/mu_prime`.
- **Challenge** $q' \leftarrow P'$ (`bitz/qprime`), $P'$ the primes in $[2^{a-1}, 2^a)$,
  $a = 128 - r_1$, so $\max P' < 2^{128}/\ell_1$.
- **Both parties set** $\lambda[\mathit{row}] := \mathrm{lift}_q(u1[\mathit{row}]) \bmod q'$,
  $\bar u2[\mathit{col}] := \mathrm{lift}_q(u2[\mathit{col}]) \bmod q'$, $\bar\mu := \mu' \bmod q'$.

BitZ Round 1 always runs, in both openings.

### §5.5 Round 2: column sums

- **Prover** sends $\mu_{col} := \sum_{\mathit{row}}\lambda[\mathit{row}]\cdot
  H[\mathit{row}][\mathit{col}] \in Z$ for every $\mathit{col} < \ell_2$, as one message
  (`bitz/mu_col`, the $\ell_2$ integers in column order).
- **Verifier** checks $0 \le \mu_{col} \le (q'-1)\cdot\ell_1$ for every column, and
  $\sum_{\mathit{col}}(\mu_{col} \bmod q')\cdot\bar u2[\mathit{col}] \equiv \bar\mu \pmod{q'}$.

The range check together with $\mathrm{ord}(\zeta) > (q'-1)\ell_1$ makes the GKR claim below
equivalent to an integer equality.

### §5.6 GKR for the grand products in the exponent

**Values.** $y_{\mathit{row}} := \zeta^{\lambda[\mathit{row}]}$, $d_{\mathit{col}} :=
\zeta^{\mu_{col}}$, $G[\mathit{row}][\mathit{col}] := H[\mathit{row}][\mathit{col}] \in \{0,1\}
\subset K$. **Claim:** for every column, $\prod_{\mathit{row}}\big((y_{\mathit{row}} - 1)
G[\mathit{row}][\mathit{col}] + 1\big) = d_{\mathit{col}}$ in $K$.

**Layers**, over $K$: $L_{r_1}[\mathit{row}][\mathit{col}] := (y_{\mathit{row}} -
1)G[\mathit{row}][\mathit{col}] + 1$; for $i = r_1 - 1, \dots, 0$: $L_i[b][\mathit{col}] :=
L_{i+1}[2b][\mathit{col}]\cdot L_{i+1}[2b+1][\mathit{col}]$, $b < 2^i$; honestly
$L_0[0][\mathit{col}] = d_{\mathit{col}}$. As MLEs, $L_i$ has $i$ row variables (little-endian)
then $r_2$ column variables; in $\tilde L_{i+1}(z, b, c)$, $z$ is the lowest row bit.

**Protocol.**
1. **Batching the columns.** The verifier draws $\alpha^{(0)} \in K^{r_2}$ (`gkr/alpha0/<k>`,
   right after `bitz/mu_col`) and computes $C^{(0)} := \sum_{\mathit{col}} d_{\mathit{col}}\,
   \mathrm{eq}(\alpha^{(0)}, \mathit{col})$ from the $\mu_{col}$.
2. **Layers** $i = 0, \dots, r_1 - 1$:
   1. sum-check over $i + r_2$ variables $(b, c)$, degree 3 (`gkr/<i>/sc/<j>`), on
      $C^{(i)} = \sum_{(b,c)}\tilde L_{i+1}(0,b,c)\,\tilde L_{i+1}(1,b,c)\,\mathrm{eq}((b,c),
      \alpha^{(i)})$, ending at $(r_b, r_c)$ with reduced claim $v$;
   2. the prover sends $a_0 = \tilde L_{i+1}(0, r_b, r_c)$ and $a_1 = \tilde L_{i+1}(1, r_b, r_c)$
      as one message (`gkr/<i>/a`); the verifier checks $v = a_0 a_1\,\mathrm{eq}((r_b, r_c),
      \alpha^{(i)})$;
   3. the verifier draws $\beta^{(i)} \in K$ (`gkr/<i>/beta`) and sets $\alpha^{(i+1)} :=
      (\beta^{(i)}, r_b, r_c)$, $C^{(i+1)} := a_0 + \beta^{(i)}(a_0 + a_1)$.
3. **Output.** Split $\alpha^{(r_1)} = (\alpha_{row} \in K^{r_1}, \alpha_{col} \in K^{r_2})$ and set
   $\tau1[\mathit{row}] := (y_{\mathit{row}} - 1)\,\mathrm{eq}(\mathit{row}, \alpha_{row})$,
   $\tau2[\mathit{col}] := \mathrm{eq}(\mathit{col}, \alpha_{col})$, $\tau := \tau1\otimes\tau2$
   indexed by $p = \mathit{row}\cdot\ell_2 + \mathit{col}$. The claim on $g \in K^\ell$ is
   $\langle\tau, g\rangle = \theta_{lin} := C^{(r_1)} + 1$.

### §5.7 The preliminary sum-check

**Claim:** $\theta_{lin} = \sum_{p\in\{0,1\}^L}\tilde\tau(p)\,\tilde g(p)$, over $L$ variables,
degree 2 (`rs/pre/<j>`), challenges $\rho = (\rho_0, \dots, \rho_{L-1})$ in $K$. Write $\rho_v :=
(\rho_0..\rho_6)$ (the packed variables) and $\rho_w := (\rho_7..\rho_{L-1})$ (the variables of
$t'$).

**The verifier's $\tilde\tau(\rho)$**, with $\rho_{lo} := (\rho_0..\rho_{r_2-1})$ and $\rho_{hi} :=
(\rho_{r_2}..\rho_{L-1})$: $\tilde\tau(\rho) = \tilde\tau2(\rho_{lo})\,\tilde\tau1(\rho_{hi})$,
$\tilde\tau2(\rho_{lo}) = \mathrm{eq}(\rho_{lo}, \alpha_{col})$, $\tilde\tau1(\rho_{hi}) =
\sum_{\mathit{row}}(y_{\mathit{row}} - 1)\,\mathrm{eq}(\mathit{row}, \alpha_{row})\,
\mathrm{eq}(\mathit{row}, \rho_{hi})$. The final check of this sum-check is (R2) of §5.8.

### §5.8 The ring switch

**Tensor algebra.** $A = K\otimes_{\mathbb F_2}K$ is stored as 128 columns $\hat s^{col}_v \in
K$; the rows are the transpose of the $128\times128$ bit matrix: $\mathrm{bit}_v(\hat s^{row}_u) =
\mathrm{bit}_u(\hat s^{col}_v)$, since $\hat s = \sum_v\hat s^{col}_v\otimes x^v = \sum_u
x^u\otimes\hat s^{row}_u$.

**Steps** [DP24, Construction 3.1]:
1. **First message.** The prover sends $s \in K$ (`rs/s`) and $\hat s$ as its 128 column elements
   (`rs/shat`). Honestly $s := \tilde g(\rho)$ and $\hat s^{col}_v := \sum_j g[128j + v]\,E(j)$
   with $E(j) := \mathrm{eq}(\rho_w, j)$, $j < 2^{n'}$.
2. **Verifier checks** **(R2)** $\tilde\tau(\rho)\cdot s = h_{L-1}(\rho_{L-1})$, the preliminary
   sum-check's final check; and **(R3)** $s = \sum_v\mathrm{eq}(\rho_v, v)\,\hat s^{col}_v$, $v$ a
   7-bit little-endian index.
3. **Batching challenge** $r'' \in K^7$ (`rs/rpp/<u>`, $u < 7$). Set $s_0 := \sum_u\mathrm{eq}(r'',
   u)\,\hat s^{row}_u$.
4. **Sum-check** over $n'$ variables, degree 2 (`rs/sc/<j>`), challenges $r' \in K^{n'}$, on
   $s_0 = \sum_j\tilde A(j)\,\tilde t'(j)$ with $A(j) := \sum_{u<128}\mathrm{eq}(r'',
   u)\,\mathrm{bit}_u(E(j))$.
5. **Final message** $s' := \tilde t'(r')$ (`rs/s_prime`).
6. **Verifier** computes $c := \tilde A(r') = \sum_u\mathrm{eq}(r'', u)\,e^{row}_u$ with
   $e^{row}_u := \sum_j\mathrm{bit}_u(E(j))\,\mathrm{eq}(j, r')$ (directly, or in closed form in
   the tensor algebra [DP24, Remark 3.4]; the value is the same), and checks **(R5)**
   $h_{n'-1}(r'_{n'-1}) = c\cdot s'$.
7. **Output:** the claim $\tilde t'(r') = s'$ on the committed $t'$, passed to Ligerito with $w_0 :=
   \mathrm{eq}(r', \cdot) \in K^{2^{n'}}$ and $\sigma_0 := s'$.

The variable order of `Pack`, of the preliminary sum-check and of Ligerito's `vec` agree (§0.2).

### §5.9 Ligerito

**Parameters** [Lig], in the normalized form below:
- **Levels** $i = 0, \dots, r$ with $k_0 + c_0 = n'$ and $k_{i-1} = c_i + k_i$, every $c_i \ge 1$.
- **Codes.** $C_i$ is Reed–Solomon of dimension $2^{k_i}$ and length $N_i = 4\cdot 2^{k_i}$ (rate
  $1/4$) on an $\mathbb F_2$-subspace of $K$ (§5.1.4).
- **Queries.** $t_i = 148$ per level: $(1-\delta)^{148} = (5/8)^{148} < 2^{-100}$ with $\delta = 3/8$
  (unique decoding; no Johnson-bound parameters, no out-of-domain round). Any $(\rho_i, t_i)$ with
  $t_i\log_2(2/(1+\rho_i)) \ge 100$ is admissible; the implementation uses $\rho = 1/4$, $t = 148$.
- **Grinding.** Each sum-check round of a level with $N_i > 2^{28}$ is ground by $\lceil\log
  N_i\rceil - 28$ bits.
- **The shape the implementation uses** (`compact_shape`): the shape of smallest expected proof size
  over $c_i \in [1, 7]$, with every $N_i \le 2^{28}$ whenever $n' + 2 \le 35$ (so no level is
  ground at the run's sizes). Any shape meeting the constraints above is sound. The shape is part
  of the parameters: it is bound in `serialize(params)`, and the verifier derives it itself.

**State.** $w_0 = \mathrm{eq}(r', \cdot)$, $\sigma_0 = s'$, $M_0 = \mathrm{Mat}_{c_0}(t')$, $U_0 =
F$ (already committed).

**For each level $i = 0, \dots, r$:**
1. **Commit and query** ($i \ge 1$). The prover sets $f_{i-1} := \mathrm{Fold}(M_{i-1},
   \alpha_{i-1})$, $M_i := \mathrm{Mat}_{c_i}(f_{i-1})$, encodes each column, $U_i[\cdot, x] :=
   \mathrm{Enc}_i(M_i[\cdot, x])$, and sends the Merkle root of $U_i$, one leaf per row
   (`lig/<i>/root`). Challenge $S_{i-1} = (s_1, \dots, s_{t_{i-1}})$, positions in $[0, N_{i-1})$,
   independent, with replacement (`lig/<i−1>/queries`).
2. **Expected symbols and batching** ($i \ge 1$). The prover sends $v_{i-1,u} :=
   \mathrm{Enc}_{i-1}(f_{i-1})[s_u]$, $u = 1..t_{i-1}$, as one message (`lig/<i−1>/v`). Challenge
   $\beta_i \in K$ (`lig/<i>/beta`). Both parties set $w_i := w'_{i-1} + \sum_u\beta_i^u\,
   g_{i-1,s_u}$ and $\sigma_i := \sigma'_{i-1} + \sum_u\beta_i^u\,v_{i-1,u}$, with powers
   $\beta_i^1, \dots, \beta_i^{t}$, one per sampled position, repeats included.
3. **Sum-check of level $i$** over the $c_i$ lowest variables of $\sum_j\hat w_i(j)\,\hat M_i(j)$,
   $j \in \{0,1\}^{c_i + k_i}$, $\mathrm{vec}(M_i)$ indexed as in §0.2; degree 2 (`lig/<i>/sc/<j>`,
   with `…/nonce` when ground); claim $\sigma_i$; challenges $\alpha_i = (\alpha_{i,1}, \dots,
   \alpha_{i,c_i})$. Set $\sigma'_i := h_{i,c_i}(\alpha_{i,c_i})$ and $w'_i := (\hat w_i(\alpha_i,
   y))_{y < 2^{k_i}}$.

**Final round.** The prover sends $f_{fin} := \mathrm{Fold}(M_r, \alpha_r) \in K^{2^{k_r}}$ in full
(`lig/fin`). Challenge $S_r$: $t_r$ positions in $[0, N_r)$ (`lig/<r>/queries`). Then the opened rows
of $U_0, \dots, U_r$ with their Merkle paths (`lig/<i>/opening`, $i = 0..r$, §6.5).

**Verifier checks**, rows opened by Merkle paths:
- **(C1)** all sum-check consistency checks of all levels;
- **(C2)** for $i < r$ and each $u$: $\sum_x\mathrm{eq}(\alpha_i, x)\,U_i[s_u, x] = v_{i,u}$ (the
  opened row $s_u$ of $U_i$, folded at $\alpha_i$);
- **(C3)** for each $u$: the opened row $s_u$ of $U_r$, folded at $\alpha_r$, equals
  $\mathrm{Enc}_r(f_{fin})[s_u]$ (the verifier computes all of $\mathrm{Enc}_r(f_{fin})$);
- **(C4)** $\sigma'_r = \langle w'_r, f_{fin}\rangle$.

The verifier may hold $w'_0$ as a full vector or compute it as a product of `eq` tables; the value
and the checks are the same.

### §5.10 The parameters of the two openings at F47

| | weight opening $\theta$ | witness opening $w$ |
|---|---|---|
| $b$, $F$, $\theta_{split}$ | 38, 32, 6/10 | 72, 47, 6/10 |
| $n^{used}$, $k_\star$ | 124,439,808, 27 | projected 1,819,452,416, 31 |
| $L_0$, $r_1$, $\ell_1$ | 33, 19, $2^{19}$ | 37, 22, $2^{22}$ |
| $c$ (used slots), $r_2$ | 238, 14 | 434, 15 |
| $L$, $n'$, $a$ | 33, 26, 109 | 37, 30, 106 |
| Round-1 grinding $\gamma_1$ | 1 bit | 4 bits |
| Ligerito rate, $t_i$ | 1/4, 148 | 1/4, 148 |
| Ligerito shape $(c_i, k_i)$ | `compact_shape(26)` | `compact_shape(30)` |

- **The witness column** is computed with the shape rule of §5.1.2 from the projected
  $n_w^{used}$ of §0.4. The run's values of $L$, $r_1$, $r_2$ and $c$ are **[printed by the
  run]**.
- **The Ligerito shapes** $(c_i, k_i)$ of both openings are derived by `compact_shape` and printed
  as `ligerito_levels`: θ opening **[printed by the run]**; $w$ opening **[printed by the run]**.

### §5.11 How the openings' claims connect to Π_IOR's

- Π_IOR's final claims (§4.4) state $y_\star$, an evaluation of the offset values $f^+_\star$
  at $\beta_\star$; $y_\star - \omega_\star(\beta_\star)$ is then the block value
  $\tilde z^\star(\beta_\star)$, which enters $c_0$ through $\sigma_\star(\beta)$.
- Π_prod adds the factor claims; the batching and the claim reduction (§4.6) turn each oracle's
  list of linear claims into one evaluation claim, $\mu_\star = y'_\star$ at $\varrho^\star$, both at
  the same $q$.
- The tensor split (§5.3) rewrites $\mu_\star$ as the bilinear form in $u1$, $u2$ and the bit matrix
  $H$ of the committed oracle; the factor $D_\star^{-1}2^t$ in $u2$ undoes the bit decomposition, and
  the low-bit rows make the slot structure separate. From there each opening is BitZ's protocol on
  that oracle's root: `cm` for $\theta$ (rows of the stored $F_\theta$), the root absorbed as
  `ior/commitment` for $w$.
- No `+2^{b-1}` appears in the opening claims: the claim is on $D^{-1}f^+$, and $\omega_\star$
  accounts for the offset on the Π_IOR side.

---------------------------------------------------------------------------------------------

## §6. Fiat–Shamir

The interactive protocol of §4 and §5 is compiled by the BCS transform [BCS16] with grinding, with
SHA-256 as the hash $H$ (256-bit output).

### §6.1 Framing, tags, and the initial state

- **Framing.** Every hash input is a sequence of fields, each prefixed by its length in bytes as a
  `u64` little-endian. This includes the state, tags, labels, messages, counters and nonces.
- **Tags.** Every input carries a tag naming its kind: `init`, `absorb`, `chal`, `after`, `pow`,
  `leaf`, `node`. The tag comes right after the state when there is one, and first otherwise.
- **Initial state.**
  $$\mathrm{st}_0 := H\big(\texttt{init}\,\|\,\texttt{spain-bitz-nizk-v2}\,\|\,
  \mathrm{serialize(params)}\,\|\,H(\text{instance})\big),$$
  framed, with $H(\text{instance})$ of §4.8.
- **`serialize(params)`**: fields each framed by a `u32` little-endian length, then the whole is
  one field of $\mathrm{st}_0$:
  - Π_IOR's fields: `params-v2`, `hash=sha256`, `rounds=coefficients`, `n_x=2^96`,
    `batching=independent`, `rpub=2^24`;
  - then **two BitZ blocks, weights first**, each: `bitz-v2`, `oracle=theta` (or `oracle=w`),
    `field=gf2^128-ghash`, `zeta=x`, `b=<b>`, `n_used=<n>`, `theta_split=6/10`, `r1=<r₁>`,
    `r2=<r₂>`, `c=<c>`, `grind1=<γ₁>`, `rate=1/4`, then per Ligerito level
    `lig<i>=c<c_i>,k<k_i>,t<t_i>,grind<bits>`.

  Every parameter that changes the transcript or a check is in it, or in $H(\text{instance})$.
  The domain tag and the first fields keep proofs of this protocol apart from proofs of any other
  version.

### §6.2 Absorbing messages and drawing challenges

- **Absorb.** $\mathrm{st} \leftarrow H(\mathrm{st}\,\|\,\texttt{absorb}\,\|\,\mathit{label}\,\|\,
  \mathit{message})$. An oracle is absorbed as its Merkle root. Every message is absorbed, in the
  order of §6.6, before the next challenge.
- **Challenge stream.** $R(\mathit{ctr}) := H(\mathrm{st}\,\|\,\texttt{chal}\,\|\,\mathit{label}\,\|\,
  \mathit{ctr})$ for $\mathit{ctr} = 0, 1, \dots$ (`u64`), consumed as bytes, 32 per block.
- **After a challenge** is derived: $\mathrm{st} \leftarrow H(\mathrm{st}\,\|\,\texttt{after}\,\|\,
  \mathit{label}\,\|\,\mathit{challenge})$, so that later challenges depend on it. A challenge is
  absorbed as 16 bytes (`F_q`, `K`, primes as `u128` little-endian), or for query positions as the
  $t$ positions in drawing order, `u64` each.
- **Labels** are fixed ASCII strings per message and per challenge (§6.6). In the two openings
  every label, those of the stream, of `after` and of grinding included, carries the prefix `th/`
  (weights) or `w/` (witness).

### §6.3 Sampling challenges; primality

Rejection sampling is exact:

| Challenge | Rule |
|---|---|
| `K` element | 16 bytes from the stream |
| `F_q` element | 16 bytes as a `u128` little-endian; accept if $< q$, else take the next 16 bytes |
| query position in $[0, N_i)$ | 8 bytes as a `u64` little-endian, keep the low $\log N_i$ bits ($N_i$ is a power of two, so exactly uniform); the $t$ positions of a round are drawn in order, independently, with replacement, then absorbed in one `after` |
| $q \in P$ | 16 bytes as a `u128` → $c$; set bit 127; accept if prime, else the next 16 bytes |
| $q' \in P'$ | 16 bytes as a `u128`; keep the low $a$ bits and set bit $a-1$, so $c \in [2^{a-1}, 2^a)$ is exactly uniform; accept if prime, else the next 16 bytes |

A vector challenge in $K^d$ is drawn as $d$ separate `K` challenges with labels `…/<k>`, $k < d$.

**Primality: the Baillie–PSW test, and the deviation.** The proof assumes an exact membership test.
The implementation uses Baillie–PSW: trial division by the primes below 1000, then a strong
Miller–Rabin test to base 2, then a strong Lucas test with Selfridge's parameters (method A: the
first $D$ in $5, -7, 9, -11, \dots$ with Jacobi symbol $(D/n) = -1$, $P = 1$, $Q = (1-D)/4$),
after rejecting perfect squares. No counterexample is known, but the test is not proved correct for
128-bit inputs. **This is the recorded deviation of §2.3.** The optional hardening (the verifier
rejects earlier candidates only on a Miller–Rabin "composite" verdict, which is always correct, and
the prover attaches a Pocklington certificate for the accepted prime) would make sampling exact; it
is not implemented (§7).

### §6.4 Grinding

For a round with $\gamma > 0$ bits:
1. After absorbing the round's message, the prover searches a nonce (`u64`) such that the low
   $\gamma$ bits of the integer formed by the first 16 bytes of $H(\mathrm{st}\,\|\,\texttt{pow}\,\|\,
   \mathit{label}\,\|\,\mathit{nonce})$, read little-endian, are zero; $\gamma \le 64$. The label is
   that of the message just absorbed. The reference prover returns the smallest such nonce.
2. The prover sends the nonce; the verifier recomputes the hash and checks the bits. It accepts any
   nonce that passes.
3. The nonce is absorbed as a message with label `<label>/nonce`; then the challenge is drawn.

The `pow` and `chal` tags keep the grinding hash independent of the challenge stream. Ground rounds:
BitZ Round 1 of each opening ($\gamma_1$ bits on `bitz/mu_prime`), and every sum-check round of a
Ligerito level with $N_i > 2^{28}$ (on `lig/<i>/sc/<j>`). No Π_IOR or Π_prod round is ground.

### §6.5 Merkle trees and openings

- **Hashes.** Leaf $= H(\texttt{leaf}\,\|\,\text{row bytes})$, a row's bytes being its `K` elements,
  16 bytes each; node $= H(\texttt{node}\,\|\,\mathit{left}\,\|\,\mathit{right})$. The number of
  leaves ($N_i$) is a power of two.
- **Openings.** Each opening message `lig/<i>/opening` holds the rows for the **distinct** queried
  positions in increasing order, then the deduplicated authentication paths. The verifier computes
  the distinct sorted set from its own $S_i$, never from the proof, and checks each of the $t_i$
  queried positions, repeats included, against the row opened for it.
- The openings are absorbed after the last challenge; this has no effect on soundness and keeps
  every message absorbed.

### §6.6 The transcript, in order

Π_IOR and Π_prod (no prefix):

| Step | Message labels (content) | Challenge labels |
|---|---|---|
| Round 1 | `ior/cm_theta` (`cm`), `ior/commitment` (root of $F_w$), `ior/S` (integer $S$) | `ior/q` |
| Zero-check | `ior/zc` (empty) | `ior/tau/<k>`, $k < s$; then `ior/lambda` |
| First sum-check, $j < s$ | `ior/sc1/<j>` (5 coefficients) | `ior/sc1/<j>/r` |
| Batching | `ior/v` ($v_0..v_5$) | `ior/gamma` |
| Second sum-check, $j < k$ | `ior/sc2/<j>` (3 coefficients) | `ior/sc2/<j>/r` |
| Final claims | `ior/final` ($u_0..u_5$, $u_z$, $y_\theta$, $y_w$) | none |
| Product sum-check, $j < \kappa$ | `prod/sc/<j>` (3 coefficients) | `prod/sc/<j>/r` |
| Factor values | `prod/factors` (in block order, left before right; possibly empty) | `prod/phi/theta/<c>`, $c < \lvert L_\theta\rvert$; then `prod/phi/w/<c>`, $c < \lvert L_w\rvert$ |
| Reduction on $\theta$, $j < k_\theta$ | `red/theta/sc/<j>`; then `red/theta/y` ($y'_\theta$) | `red/theta/sc/<j>/r`; none |
| Reduction on $w$, $j < k_w$ | `red/w/sc/<j>`; then `red/w/y` ($y'_w$) | `red/w/sc/<j>/r`; none |

Then the **weight opening**, every label below prefixed `th/`, and after its last message the
**witness opening**, every label prefixed `w/`:

| Step | Message labels (content) | Challenge labels |
|---|---|---|
| BitZ Round 1 | `bitz/mu_prime` (integer $\mu'$); if $\gamma_1 > 0$, `bitz/mu_prime/nonce` (the `pow` hash on `bitz/mu_prime`) | `bitz/qprime` |
| BitZ Round 2 | `bitz/mu_col` (the $\ell_2$ integers, one message) | `gkr/alpha0/<k>`, $k < r_2$ |
| GKR layer $i < r_1$, round $j < i + r_2$ | `gkr/<i>/sc/<j>` (4 coefficients) | `gkr/<i>/sc/<j>/r` |
| | `gkr/<i>/a` ($a_0\,\|\,a_1$) | `gkr/<i>/beta` |
| Preliminary sum-check, $j < L$ | `rs/pre/<j>` (3 coefficients) | `rs/pre/<j>/r` |
| Ring switch | `rs/s`, then `rs/shat` (128 elements) | `rs/rpp/<u>`, $u < 7$ |
| | `rs/sc/<j>`, $j < n'$ (3 coefficients) | `rs/sc/<j>/r` |
| | `rs/s_prime` | none |
| Ligerito level 0, $j < c_0$ | `lig/0/sc/<j>` (and `lig/0/sc/<j>/nonce` when ground) | `lig/0/sc/<j>/r` |
| Ligerito level $i = 1..r$ | `lig/<i>/root` | `lig/<i−1>/queries` |
| | `lig/<i−1>/v` ($t_{i-1}$ elements, one message) | `lig/<i>/beta` |
| | `lig/<i>/sc/<j>`, $j < c_i$ (and `…/nonce` when ground) | `lig/<i>/sc/<j>/r` |
| Ligerito, final | `lig/fin` ($f_{fin}$) | `lig/<r>/queries` |
| Openings | `lig/<i>/opening`, for $i = 0..r$, absorbed last | none |

### §6.7 The proof object

The proof holds the prover's messages in the order of §6.6: `cm`, the root of $F_w$, $S$; the $s$
polynomials of degree 4; $v_0..v_5$; the $k$ polynomials of degree 2; the nine final values; the
$\kappa$ product polynomials; the factor values; the two reductions' polynomials with $y'_\theta$
and $y'_w$; the weight opening; the witness opening. Each opening holds $\mu'$ and its nonce (if
ground), the $\ell_2$ column sums, the GKR layers' polynomials and $(a_0, a_1)$, the preliminary
sum-check, $s$, $\hat s$, the ring-switch sum-check and $s'$, then Ligerito's level sum-checks (with
their nonces), roots, expected symbols, $f_{fin}$ and openings. $\mu_\star$, $\varrho^\star$,
$\beta_w$ and every challenge are not sent: the verifier recomputes them. The proof file's byte
layout is the implementation's; the verifier refuses a proof whose re-encoding differs from its
bytes.

### §6.8 The error budget and the compiler constant

`error_budget()` lists one row per kind of round: its name, $\log_2$ of its round-by-round error
before grinding, its grinding bits and its count. Π_IOR's and Π_prod's rows come first, then the
rows of the weight opening, then those of the witness opening. Prover and verifier assert, before
the transcript, that **every row is at most $2^{-100}$ after grinding**. The rows, under the names
the code prints, with their formulas and F47 values, are in Appendix B; each run prints the table
(JSON keys `round`, `log2_error`, `grinding`, `count`, `log2_after_grinding`).

- **The $q \leftarrow P$ row** is $t/\lvert P\rvert$ with $t := \lfloor(544 + 4(F_g + r_0))/127
  \rfloor$, valid for $24 \le r_0 \le 58$ and (A6^ty), and the proved bound $1/\lvert P\rvert <
  146.72\cdot 2^{-127}$ ($\lvert P\rvert > 2^{119.80}$). At F47 ($F_g = 47$, $r_0 = 24$), $t = 6$.
  The bound is uniform over the admissible class.
- **The other Π_IOR and Π_prod rows** are $(s+1)/2^{127}$ for $(\tau, \lambda)$, $4/2^{127}$ per
  first sum-check round, $5/2^{127}$ for $\gamma$, $2/2^{127}$ per round of the second, product and
  reduction sum-checks, and $1/2^{127}$ for the batching $\varphi$. All of them together stay below
  $2^{-116}$, so no Π_IOR or Π_prod round is ground.
- **Per opening:** BitZ Round 1, $\kappa_0 < (5\ln 2/3)(257 + L)\,2^{r_1-127}$, ground by
  $\max(0, r_1 - 18)$ bits; GKR $r_2/2^{128}$ for $\alpha^{(0)}$, $3/2^{128}$ per round, $1/2^{128}$
  per unification; $2^{-127}$ per preliminary and ring-switch sum-check round; $7/2^{128}$ for
  $r''$; per Ligerito level $\max(2, N_i)/2^{128}$ per sum-check round, $t_{i-1}/2^{128}$ for the
  batching $\beta_i$, $(5/8)^{t_i}$ for the queries.
- **The rows do not depend on $m$.** Adding rows adds first-sum-check rounds; this holds as long as
  $m, n \le 2^{32}$.
- **The compiled argument.** With a 256-bit hash and every row at most $2^{-100}$ after grinding
  ($\kappa^* \le 2^{-100}$), the compiled argument's knowledge error is the bound of §2.1 (proofs
  available from the authors). Its simpler form $(h_\theta + Q + N_V)\cdot c_H\cdot 2^{-100}$
  has $c_H = 2$.

### §6.9 Requirements an implementation must meet

Deviations from these break the proofs:
1. `cm`, the root of $F_w$ and $S$ are absorbed before $q$; $\tau, \lambda$ are drawn after $q$ and
   before the first sum-check message. $S$ counts approximate rows only.
2. No product value is committed or sent; no exact row touches a product column.
3. Factor claims are linear claims on the factor's positions (on its support), never evaluations
   of an oracle at a point. The support is in both the factor and its claim vector.
4. Batching uses independent coefficients; `prod/factors` is absorbed before any $\varphi$ is drawn,
   and both lists are batched in the same round.
5. The verifier computes $\omega_\star$, every $\tilde v$, every matrix value and every packed
   placement's pieces from the instance and its own challenges.
6. Each oracle is encoded with rows on the low bits of the index, slots of exactly $b_\star$
   columns, and empty slots holding zero.
7. The weight opening comes before the witness opening, each with its own parameters, and BitZ
   Round 1 always runs in both, with both of its checks and $q' \in P'$, $a = 128 - r_1$.
8. Round 2's range check, unique-decoding Ligerito parameters, batching by powers of one $\beta$,
   queries with replacement, one leaf per row, and the folding order as stated.
9. The ring-switch checks R2, R3 and R5 exactly as in §5.8.
10. Every prover message is absorbed before the next challenge; the statement is bound in
    $\mathrm{st}_0$; rejection sampling is exact; grinding is as in §6.4.
11. The format check runs before the transcript starts; the honest prover aborts as in §4.9.
12. The templates that the verifier hashes (§4.8, item 1b), checks (§3.11) and evaluates (§4.7.5) are
    one description, read by one parser. A verifier that evaluated anything else, such as matrices
    expanded elsewhere, would be the verifier of another instance.

---------------------------------------------------------------------------------------------

## §7. Not implemented

- **A commitment to the matrices**, made once per shape, from which the verifier would check its
  evaluation (it evaluates the templates of §3.12 itself, §4.7.5).
- **The pieced product block** (a product block restricted to a triangle).
- **The float-GPT-2 statement** (that the reply is float GPT-2's greedy reply, under a measured
  assumption on the circuit's gains). It is published only as the disclaimer of §1.3.

Also not implemented: blocks with a public matrix, supports other than `tril`, `dyadic-tril` with
$d \ne 0$ or $\tau = 1$ (also in a template's pair), several widths in one oracle, and zero
knowledge.

---------------------------------------------------------------------------------------------

## Appendix A. Map of old tags

The code's comments cite working documents that do not ship. This table maps each of their tags to
the section of this document that now holds its content. Tag families: `v2-§n` (the pinned
specification of Π_IOR v2), `A1`–`A13` (its errata), `S-§n` (the addendum on factors with a public
support), `M-§n` (the addendum on the margin rows), `R-§n` (the addendum on packed triangles and
supported rounding blocks), `TM-§n` (the addendum on templates), `V2-Qn` (questions on the
specification and their answers), and `BitZ §n` (the earlier specification of the BitZ commitment
and its transcript, cited in the code as `PROTOCOL.md §n`). "Dropped" means that the content is not
part of the protocol as implemented.

| Old tag | Content | Now in |
|---|---|---|
| `v2-§1` | statement and instance | §1.1, §3 |
| `v2-§1.1` | the three grids | §3.1 |
| `v2-§1.2` | two row structures, relation, size `s`, class of a row | §1.1, §3.3 |
| `v2-§1.3` | columns of `z`, product block descriptor, placements, structural rules, rounding blocks | §3.2, §3.4, §3.5, §3.6 |
| `v2-§1.4` | who builds the instance, public factors, format check, `cm` pinned | §3.5.2, §3.8 |
| `v2-§1.5` | hypotheses of `assert_parameters()` | §3.11 |
| `v2-§2` | the two oracles, typed encoding | §5.1, §5.2 |
| `v2-§2.1` | values and widths | §5.1.1 |
| `v2-§2.2` | bit matrix with rows on the low bits, slots, empty slots | §5.1.2 |
| `v2-§2.3` | the weight commitment, once per model | §5.2 |
| `v2-§3` | Π_IOR v2, notation | §4 |
| `v2-§3.1` | Round 1: `cm`, root of `F_w`, `S`, `q` | §4.1 |
| `v2-§3.2` | zero-check challenge | §4.2 |
| `v2-§3.3` | the two sum-checks, final claims, `ω`, `c_0` | §4.3, §4.4 |
| `v2-§3.4` | Π_prod, claim lists, batching, claim reductions | §4.5, §4.6 |
| `v2-§4` | domain separation, `H(instance)`, `serialize(params)`, labels, proof object | §4.8, §6.1, §6.6, §6.7 |
| `v2-§5` | the two BitZ openings, typed tensor split | §5.3, §5.10, §5.11 |
| `v2-§6` | error budget and grinding; compiled statement (replaced by A9) | §6.8, Appendix B, §2 |
| `v2-§7` | fidelity requirements | §6.9 |
| `v2-§8` | tests | Dropped (tests of the implementation, not protocol) |
| `v2-App.A` | GPT-2 parameters (non-normative) | §0.4 (the run's values); the rest dropped |
| `v2-App.B` | what is not in v2 | §7 |
| `A1` | honest side as an ∞-norm bound (replaced by A10) | §1.1 (A10) |
| `A2` | `t = 0`, `f = 0` at unused positions of used slots | §5.1.1, §5.2 |
| `A3` | range of the sum in `y′_⋆` | §4.6 |
| `A4` | dummy weight oracle | §3.9 |
| `A5` | protocol with no product block | §4.5 |
| `A6` | constants inside a factor's placement forced by exact rows | §3.3 |
| `A7` | the token ids: prompt, then claimed reply | §3.5.2, §3.8, §4.8 |
| `A8` | constant scales of a factor in `g_p` | §3.6.1 |
| `A9` | compiled statement replaced | §2 |
| `A10` | honest side `‖E‖₂ ≤ ε` | §1.1 |
| `A11` | margin block checks: `g = 1`, no bias, the reply's rule, `T > ε` | §3.11 |
| `A12` | rule for `T` against float GPT-2 | §7 (not implemented); §1.3 |
| `A13` | the threshold `T = 2^−23` at F47 | §0.4, §1.2 |
| `S-§1` | what a public support changes | §3.5.3 |
| `S-§2` | the support of a factor, rules | §3.5.3 |
| `S-§3` | Π_prod with a support | §4.5, §4.6 |
| `S-§4` | the verifier's `ṽ` for a supported factor | §4.6 |
| `S-§5` | digest tags `theta-supp`, `w-supp` | §4.8 |
| `S-§6` | erratum A6 restated | §3.3 |
| `S-§7` | `assert_parameters()` for supports | §3.11 |
| `S-§8` | honest prover and compiler with supports | §4.9 |
| `S-§9` | tests | Dropped (tests) |
| `S-§9.2` | test: a product that uses a masked entry is rejected | §3.5.3, §6.9 (the rule it tests) |
| `S-§9.5` | test: the closed form against the naive sum | §4.6 (the closed form it tests) |
| `S-§10` | for information (`κ ≤ 32` explicit; uncovered supports) | §3.5.1, §7 |
| `M-§1` | what the margin gadget adds to the statement | §1.2, §3.7 |
| `M-§2` | objects of the margin block | §3.7 |
| `M-§3` | the margin rows | §3.7 |
| `M-§4` | the verifier's closed form | §4.7.4 |
| `M-§5` | parameters, digest item 4b, honest prover | §3.11, §4.8, §4.9 |
| `M-§6` | choosing `T` against a reference | §7 (float statement not implemented); §1.3 |
| `M-§7` | why the row changed | Dropped (rationale) |
| `M-§8` | tests | Dropped (tests); the refusals it lists are §3.11 |
| `M-§9` | for information | Dropped (information) |
| `R-§0` | what the packed placement changes | §3.4.2, §3.6.2, §3.6.3 |
| `R-§1` | descriptors | §3.4.2, §3.5.4, §3.6.2 |
| `R-§1.1` | the rule `dyadic-tril` and its normative code | §3.4.2 |
| `R-§1.2` | a packed factor | §3.5.4 |
| `R-§1.3` | a supported rounding block | §3.6.2 |
| `R-§1.4` | the product block stays whole | §3.6.3 |
| `R-§1.5` | a pieced product block | §7 |
| `R-§2` | digest of packed factors and supported rounding blocks | §4.8 |
| `R-§3` | `assert_parameters()` for packed placements (as corrected: row ranges disjoint, images in range) | §3.11 |
| `R-§4` | the verifier's evaluation with packed placements | §4.6, §4.7.3 |
| `R-§5` | honest prover and compiler with packed placements | §3.10, §4.9 |
| `R-§6` | tests | Dropped (tests) |
| `R-§7` | sentences of earlier texts that the addendum changes | Dropped (incorporated in §3.4–§3.6, §3.11) |
| `R-§8` | for information; the pieced block's request | §7; the rest dropped |
| `TM-§0` | what templates change | §3.12, §4.8 |
| `TM-§1` | descriptors | §3.12 |
| `TM-§1.1` | a template: axes, pair, kinds, local entries | §3.12.1 |
| `TM-§1.2` | an address: strided coordinates, digits, packed; the forms of GPT-2 | §3.12.2; the forms in §3.10 |
| `TM-§1.3` | what a local entry means | §3.12.3 |
| `TM-§1.4` | GPT-2's 98 templates | §3.10 |
| `TM-§2` | digest item 1b | §4.8 |
| `TM-§3` | `assert_parameters()` for templates | §3.11; what it gives in §3.12.4 |
| `TM-§4` | the verifier's evaluation of templates | §4.7.5 |
| `TM-§4.1` | `prefix`, `shift_diag` | §4.7.5 |
| `TM-§4.2` | one pair of a row kind and a column kind | §4.7.5 |
| `TM-§4.3` | the cost for GPT-2; a bound on it | §4.7.5; the bound in `docs/FORMAT.md` §14.4 |
| `TM-§4.4` | the row sum of a packed range by two `prefix` | §4.7.5 (`prefix`) |
| `TM-§5` | the layout with templates; the honest prover | §3.10; the prover in the introduction |
| `TM-§6` | tests | Dropped (tests); the refusals it lists are §3.11 |
| `TM-§7` | sentences of earlier texts that the addendum changes | Dropped (incorporated) |
| `TM-§8` | for information: the prover's memory | Dropped (information) |
| `Prop 4.7` (with `TM-§`) | the bound on the multiplications of the templates' evaluation | `docs/FORMAT.md` §14.4 |
| `V2-Q1` | stored value at unused positions of used slots | §5.1.1, §5.2 |
| `V2-Q2` | the weight layout rule | §5.2 |
| `V2-Q3` | parameter strings of the BitZ blocks; prefixed labels | §6.1, §6.2 |
| `V2-Q4` | byte encoding of `H(instance)`; reply ids hashed; counts; `g_p` in an `i128` | §4.8, §3.6.1 |
| `V2-Q5` | instances with no weights | §3.9 |
| `V2-Q6` | the reductions run with `P = 0` | §4.5 |
| `V2-Q7` | GPT-2's public output: logits committed, `out` empty | §3.8, §3.10 |
| `V2-Q8` | masked attention entries | §3.3, §3.5.3 |
| `V2-Q9` | scale constants in `g_p` | §3.6.1 |
| `V2-Q10` | the selected logit at several decisions; decision-major logits | §3.7, §3.10 |
| `V2-Q11` | rounding rows hold only their descriptor | §3.6.1 |
| `V2-Q17` | margin rows with a square (superseded) | §3.7 (replaced by the margin block) |
| `V2-Q18` | the honest side is reported, not an abort | §1.1, §4.9 |
| `V2-Q19` | empty `prod/factors` absorbed | §4.5 |
| `V2-Q20` | remaining bytes of `H(instance)`; one encoding of public values | §4.8, §3.8 |
| `V2-Q21` | parameters of the one-hot rules; the reply's length | §3.5.2, §3.11 |
| `V2-Q22` | one rounding block per product block | §3.6.1 |
| `V2-Q23` | `F_c ≤ 103` against `N_X` | §3.11 |
| `V2-Q24` | gaps of a product block's piece; two public factors | §3.2, §3.5.1 |
| `V2-Q28` | `c_R` in items 8 and 4b | §3.7, §4.8 |
| `V2-Q29` | token-minor pieces for margin rows and values | §3.7 |
| `V2-Q30` | the rule for `T` against float GPT-2 | §7; §1.3 |
| `V2-Q31` | one `T` per parameter set; float reference | §0.4, §7 |
| `V2-Q34` | the margin block's hypotheses; `T > ε` | §3.11 |
| `V2-Q37` | the verifier's matrices: own build, once per shape; route (b) | §3.8; route (b) is §3.12 and §4.7.5; a commitment to the matrices in §7 |
| `V2-Q39` | overlaps of packed placements | §3.11 |
| `V2-Q40` | the parameter set F47; the disclaimer's number | §0.4, §1.3 |
| `V2-Q41` | the numeric security level | §2 |
| `BitZ §0` | conventions | §0 |
| `BitZ §0.1` | fields, `ζ` | §0.1 |
| `BitZ §0.2` | indices, MLEs, sum-checks, folding, reshaping | §0.2 |
| `BitZ §0.3` | serialization | §0.3 |
| `BitZ §1` | statement, derived sizes, who builds the instance, hypotheses (v1) | §3.8 (who builds the instance), §3.11, §5.1.2; the v1 statement and `b̄` dropped |
| `BitZ §2` | bits, packing, level-0 matrix, Reed–Solomon codes, commitment | §5.1.2, §5.1.3, §5.1.4 |
| `BitZ §3` | Π_IOR v1 | Dropped (replaced by §4) |
| `BitZ §3.1` | blocks with a public matrix; `eq` on a range | Dropped (not used; §4.8 item 2); `eq` on a range in §0.2 |
| `BitZ §4` | Π_BitZ, input check | §5, §5.3 |
| `BitZ §4.0` | tensor split | §5.3 |
| `BitZ §4.1` | Round 1 | §5.4 |
| `BitZ §4.2` | Round 2 | §5.5 |
| `BitZ §4.3` | GKR | §5.6 |
| `BitZ §4.4` | Π_iopp | §5.7, §5.8, §5.9 |
| `BitZ §4.4.1` | preliminary sum-check | §5.7 |
| `BitZ §4.4.2` | ring switch, its checks R2, R3, R5 | §5.8 |
| `BitZ §4.4.3` | Ligerito | §5.9 |
| `BitZ §5` | Fiat–Shamir transcript | §6 |
| `BitZ §5.1` | transcript, framing, tags | §6.1, §6.2 |
| `BitZ §5.2` | Merkle trees | §6.5 |
| `BitZ §5.3` | sampling, primality | §6.3 |
| `BitZ §5.4` | grinding | §6.4 |
| `BitZ §6` | 100-bit parameter set and error budget | §6.8, Appendix B (v1's Π_IOR rows dropped) |
| `BitZ §7` | proof object | §6.7 |
| `BitZ §7.1` | reference labels | §6.6 |
| `BitZ §8` | fidelity requirements | §6.9 |
| `BitZ §9` | map to unpublished notes | Dropped |

---------------------------------------------------------------------------------------------

## Appendix B. The error-budget rows

Under the names `error_budget()` prints, in the order it prints them. The rows of an opening are
printed with the prefix `θ opening: ` or `w opening: `. Values are $\log_2$ of the error before
grinding, then after grinding, at the F47 run's parameters where they are fixed before the run.

**Π_IOR and Π_prod** (no row is ground):

| Row name | Formula | Count | F47 value |
|---|---|---|---|
| `Π_IOR q ← P (t = 6 at F_g = 47, r_0 = 24)` | $t/\lvert P\rvert$, $t = \lfloor(544 + 4(F_g + r_0))/127\rfloor$, $1/\lvert P\rvert < 146.72\cdot2^{-127}$ | 1 | $-117.22$ |
| `Π_IOR zero-check (τ, λ)` | $(s+1)/2^{127}$ | 1 | $\log(s+1) - 127$: **[printed by the run]** ($-122.00$ at the projected $s = 31$) |
| `Π_IOR sum-check 1 round` | $4/2^{127}$ | $s$ | $-125.00$ |
| `Π_IOR γ` | $5/2^{127}$ | 1 | $-124.68$ |
| `Π_IOR sum-check 2 round` | $2/2^{127}$ | $k$ | $-126.00$ |
| `Π_prod product sum-check round` | $2/2^{127}$ (printed only if $\kappa > 0$) | $\kappa$ | $-126.00$ |
| `Π_prod batching φ` | $1/2^{127}$ | 1 | $-127.00$ |
| `Π_prod claim reduction round` | $2/2^{127}$ | $k_\theta + k_w$ | $-126.00$ |

**Each opening** (prefix `θ opening: `, then `w opening: `):

| Row name | Formula | Grinding | Count | $\theta$ (L = 33, $r_1$ = 19, $r_2$ = 14) | $w$ (L = 37, $r_1$ = 22, $r_2$ = 15) |
|---|---|---|---|---|---|
| `BitZ Round 1 q′ ← P′ (κ₀)` | $(5\ln2/3)(257 + L)\,2^{r_1-127}$ | $\max(0, r_1 - 18)$ | 1 | $-99.61$, 1 bit → $-100.61$ | $-96.59$, 4 bits → $-100.59$ |
| `GKR α⁽⁰⁾` | $r_2/2^{128}$ | 0 | 1 | $-124.19$ | $-124.09$ |
| `GKR sum-check round` | $3/2^{128}$ | 0 | $\sum_{i<r_1}(i + r_2)$ | $-126.42$ | $-126.42$ |
| `GKR unification β⁽ⁱ⁾` | $1/2^{128}$ | 0 | $r_1$ | $-128.00$ | $-128.00$ |
| `preliminary sum-check round` | $2^{-127}$ | 0 | $L$ | $-127.00$ | $-127.00$ |
| `ring-switch batching r″` | $7/2^{128}$ | 0 | 1 | $-125.19$ | $-125.19$ |
| `ring-switch sum-check round` | $2^{-127}$ | 0 | $n'$ | $-127.00$ | $-127.00$ |
| `Ligerito level {i} sum-check round` | $\max(2, N_i)/2^{128}$ | $\max(0, \lceil\log N_i\rceil - 28)$ | $c_i$ | $\log N_i - 128 \le -100$ | $\log N_i - 128 \le -100$ |
| `Ligerito batching β_{i}` ($i \ge 1$) | $t_{i-1}/2^{128}$ | 0 | 1 | $-120.79$ | $-120.79$ |
| `Ligerito queries, level {i}` | $(5/8)^{t_i}$ | 0 | 1 | $-100.35$ | $-100.35$ |

- For each Ligerito level $i$ the code prints, in this order, the level's sum-check row, the
  batching row $\beta_i$ (for $i \ge 1$), and the queries row; `{i}` is the level number.
- The Ligerito rows' exact values, counts and grinding bits depend on the shapes $(c_i, k_i)$ of
  §5.10: **[printed by the run]**. Whatever the shape, each level's sum-check row is at most $-100$
  after grinding.
- The tightest rows after grinding are the queries rows ($-100.35$) and, if some $N_i = 2^{28}$, a
  Ligerito sum-check row at exactly $-100$.

---------------------------------------------------------------------------------------------

## Appendix C. References

- **[BCS16]** Eli Ben-Sasson, Alessandro Chiesa, Nicholas Spooner. *Interactive Oracle Proofs.*
  2016.
- **[BitZ]** Remco Bloemen, Albert Garreta, Marcin Kostrzewa, Shreyas Londhe, Lev Soukhanov, John
  Wu. *BitZ: proofs and commitments in arbitrary rings through binary fields.* October 2026.
- **[DP24]** Benjamin E. Diamond, Jim Posen. *Polylogarithmic Proofs for Multilinears over Binary
  Towers.*
- **[Lig]** Andrija Novakovic, Guillermo Angeris. *Ligerito: A Small and Concretely Fast Polynomial
  Commitment Scheme.* May 2025.
- **[Spain]** Zachary DeStefano, Noah Golub, Zile Huang, Julius Zhang, Sam Frank, Michael Walfish.
  *Spain: Succinct proofs for numerical computations.* Proceedings of the 20th USENIX Symposium on
  Operating Systems Design and Implementation (OSDI '26), 2026.
