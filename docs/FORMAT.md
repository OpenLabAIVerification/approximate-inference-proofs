# Protocol v2: the instance files

**Status: 2026-12-16; later changes are in the dated section "Changes" at the end.**

The byte layouts of the files that `docs/PROTOCOL.md` (cited here as "PROTOCOL.md §n") leaves to
the implementation. Implemented by the loader (`nizk/ni/src/v2/format.rs`), the compiler
(`circuit/v2/`), the generator (`circuit/v3/`, §14) and the executor (`ni-v2-witness`).

**Sources.** PROTOCOL.md §3 (the instance: grids, columns, placements, product and rounding blocks,
the weight layout, public values), §4.8 (the digest) and §6.1 (`serialize(params)`).

**Reading rules.** "Bound" means that `H(instance)` (PROTOCOL.md §4.8) or `serialize(params)` changes when
the field changes; the item is named. A field that is not bound is read by the loader for a check
or for convenience only, and two files that differ only there describe the same statement.

## 0. Conventions

- **One statement shape is one directory**, the *instance directory*. Everything the verifier
  builds comes from it; the prover's inputs sit next to it (§10).
- **Integers** in binary files are little-endian. An `i128` is stored as two arrays (§3): the low
  64 bits as `u64`, the high 64 bits as `i64`; the value is `hi·2^64 + lo` (two's complement).
- **Indices** are little-endian bit strings (PROTOCOL.md §3.2–§3.6, PROTOCOL.md §0.2): the column index `c`
  of `z`, the row index of a structure, the position `x` in an oracle block.
- **JSON** (`instance.json`): integers below `2^53` are JSON numbers. Every value that may exceed
  that (the numerator `g_p`, the values of an `in` segment, `ε`) is a **decimal string**.
  Unknown keys are refused, so that a misspelt key never passes silently.
- **Grids** (PROTOCOL.md §3.1): `D_x = 2^{F_x}`, `D_θ = 2^{F_θ}`, `D_c = 2^{F_c}`, `D_g = max(D_x, D_θ)`.
  A matrix entry is a numerator over `D_c`; a public value of `z` is a numerator over `D_g`; a
  witness value is `f` over `D_x`; a weight is `t` over `D_θ`.

## 1. The files

| file | written by | read by | bound |
|---|---|---|---|
| `instance.json` | compiler | verifier, prover | field by field, §2 |
| `A.bin`, `B.bin`, `C.bin` | compiler | verifier, prover | item 1 |
| `Aex.bin`, `Bex.bin`, `Cex.bin` | compiler | verifier, prover | item 1 |
| the weight pin record: `theta_cm.json` (an in-memory weight oracle) or a store's `cm.json` (GPT-2) | the weight committer (`ni-v2-theta`, or `theta-commit`) | verifier, prover | `cm`: item 9; the shape: `serialize(params)` and items 6–7 |
| `theta.bin` | compiler (micro-benchmarks only) | prover, `ni-v2-theta` | through `cm` only |
| `witness.bin` | executor | prover | no (the witness) |
| `statement.bin` | executor (the claim); the prover copies it next to its proof | prover; verifier (from the proof's directory) | item 8 |
| `theta_layout.json` | compiler (micro-benchmarks only) | `ni-v2-theta` (copies it into the pin record) | no |
| `diag/…` | anyone | nobody | no |

The verifier reads `instance.json`, the six matrix files and the pin record, and nothing else from
the instance directory. With `templates` and `"remainder": "none"` (§14) there are no matrix files. It reads `statement.bin` and `proof.bin` from the proof's directory.

**Binaries.** `ni-prove --protocol v2 --data-dir D --model M --out O`, `ni-verify --protocol v2
--data-dir D --model M --in O` and `ni-tamper --protocol v2 …` take the instance directory
`D/M`. When `D/M/instance.json` exists, the binaries use this format and refuse `--class-file`
and every run-parameter option (`--f-x`, `--b-w`, `--eps-bits`, `--f-c`, `--theta-split`): the
instance carries them. Otherwise they use the loader of a v1 export and a class file, which stays
for three micro-benchmarks.

## 2. `instance.json`

```json
{
  "format": "spain-v2-instance", "version": 1,
  "grids": {"F_x": 47, "F_theta": 32, "F_c": 75},
  "b_w": 72, "b_theta": 38,
  "eps": {"num": "1", "den": "16777216"},
  "theta_split": "6/10",
  "layout": {"k": 23, "theta": {"c_star": 1, "k": 22, "n_used": 2362368},
             "w": {"c_star": 1, "k": 17, "n_used": 122880}, "c_one": 0},
  "theta": {"pin": "theta_cm.json"},
  "structures": {"approx_rows": 98304, "exact_rows": 0},
  "public": [{"kind": "one", "name": "1", "col0": 0, "len": 1}],
  "tokens": {"prompt": [], "reply_len": 0},
  "products": [ … §5 … ],
  "rounding": [ … §6 … ],
  "kappa": 10
}
```

| field | meaning | bound |
|---|---|---|
| `format`, `version` | `"spain-v2-instance"`, `1` | no (refused otherwise) |
| `grids.F_x`, `F_theta`, `F_c` | the three grids | item 7 (each by its exponent) |
| `b_w`, `b_theta` | the exact widths of the two oracles | item 7; `serialize(params)` (`b=` of each BitZ block) |
| `eps.num`, `eps.den` | `ε`, a positive rational | item 7 (numerator and denominator in lowest terms) |
| `theta_split` | the witness oracle's split, `"6/10"` or `"5/10"` | `serialize(params)` (the `w` block) |
| `layout.k` | `n = 2^k`, the column cube | item 6; every matrix digest (its width) |
| `layout.theta.{c_star,k,n_used}` | `c*_θ`, `k_θ`, `n_θ^used` | item 6; `n_used` also in the `θ` BitZ block |
| `layout.w.{c_star,k,n_used}` | `c*_w`, `k_w`, `n_w^used` | item 6; `n_used` also in the `w` BitZ block |
| `layout.c_one` | the column of the constant 1 | item 6 |
| `theta` | the weight oracle, §8 | `cm`: item 9; the shape: `serialize(params)` |
| `structures.approx_rows`, `exact_rows` | `m`, `m_ex` (unpadded) | item 1 (each matrix digest holds its structure's row count) |
| `public` | the public segments, §7 | item 8 (kind, first column, length, values) |
| `tokens.prompt` | the prompt's token ids (the verifier's own input) | item 8 |
| `tokens.reply_len` | the number of reply ids a statement must claim | item 8 (through the count of the reply ids) |
| `products` | the product block descriptors, in the order `p = 0, 1, …`, §5 | item 3 |
| `rounding` | the rounding block descriptors, §6 | item 4 |
| `kappa` | `κ`; the loader recomputes it and refuses a mismatch | item 5 |
| `margin` | optional: the margin block ("Changes", 2026-12-16) | item 4b |
| `templates` | optional: the entries of the six matrices as templates, §14 | item 1b |

There are no v1 blocks with a public matrix in v2's compiler output: item 2 is always the count
`0`, and the format has no field for them.

## 3. The six matrix files (`A.bin` … `Cex.bin`)

**The class of a row is the structure that holds it.** The compiler writes the two structures
directly (no class file). A row's index in its structure is its rank among the
rows of its class in the compiler's order, with zero rows inserted wherever a block needs
alignment (PROTOCOL.md §1.1, §3.3). The rows of the rounding blocks (§6) are rows of the approximate structure
with no explicit entry, and so are the rows of a template (§14), in either structure. Padding to `2^s` rows
is implicit: `rows` is the unpadded count.

| offset | field |
|---|---|
| 0 | magic `SV2M` (4 bytes) |
| 4 | version, `u32` = 1 |
| 8 | label, 8 bytes ASCII, zero-padded: `A`, `B`, `C`, `Aex`, `Bex` or `Cex` (must match the file name) |
| 16 | `rows`, `u64`: the row count of the structure (`m` for `A`, `B`, `C`; `m_ex` for the other three) |
| 24 | `nnz`, `u64` |
| 32 | `row[nnz]`, `u32` |
| | `col[nnz]`, `u32`: the column `c` of `z` in the cube `[0, 2^k)` |
| | `lo[nnz]`, `u64`, then `hi[nnz]`, `i64`: the numerator over `D_c` |

- Entries in any order. The loader sorts them, adds duplicates and drops zeros (canonical sparse
  form), and the digest is taken on that form, so the order in the file is not bound.
- Bound: item 1, one SHA-256 per matrix over `matrix-v2`, the label, the row count, the width
  `2^k`, the entry count and the canonical entries (§11).
- A numerator is at most `N_X = 2^96` in magnitude (PROTOCOL.md §3.11).

## 4. Placements and pieces

A placement of an `R × C` matrix (row index `r`, column index `c`) is a list of pieces. A piece is
the JSON array `[i0, i1, j0, j1, "row"|"col", a, base]`, as in PROTOCOL.md §3.4 and in a store's `cm.json`:

- `"row"`: `pos(r, c) = (base + (c − j0))·2^a + (r − i0)`, with `i1 − i0 ≤ 2^a`;
- `"col"`: `pos(r, c) = (base + (r − i0))·2^a + (c − j0)`, with `j1 − j0 ≤ 2^a`.

The rectangles `[i0, i1) × [j0, j1)` of the pieces partition `[R] × [C]`, the map is injective,
and every position lies in its range: below `n_⋆^used` in an oracle block (the **whole**
rectangle, also for a factor with a support), in `[0, 2^k)` in the column cube, in `[0, m)` in the
row cube of the approximate structure. A transposed use of a stored matrix is a placement with
`inner` exchanged (and `(i0, i1)` exchanged with `(j0, j1)`).

Bound: item 3 or 4, piece by piece in order: `i0, i1, j0, j1`, `inner` (`0` = row, `1` = col),
`a`, `base` (§11). Two lists of pieces that place the same matrix the same way but differ in the
split into pieces are different encodings; the compiler fixes one.

## 5. Product blocks

```json
{"M": 32, "K": 768, "N": 3072,
 "left":  {"kind": "w", "pieces": [[0, 32, 0, 768, "row", 5, 4096]]},
 "right": {"kind": "theta", "param": "h.0.mlp.c_fc.weight",
           "pieces": [[0, 512, 0, 3072, "row", 9, 0], [512, 768, 0, 3072, "row", 8, 6144]]},
 "block": [0, 32, 0, 3072, "row", 5, 8192]}
```

- `M`, `K`, `N` ≥ 1 (bound, item 3). They need not be powers of two.
- `block`: **one piece** placing `Y = X·W` (`M × N`) in the column cube. These are the product
  columns: no value of them is committed or sent (PROTOCOL.md §3.2–§3.6). They are disjoint from both oracle
  blocks, from every public segment and from every other block. Gaps inside the piece (when
  `M < 2^a`) are public columns with value `0`.
- **A factor** is one of:

| `kind` | further keys | what it is | digest tag (item 3) |
|---|---|---|---|
| `"theta"` | `pieces`; optional `support`, `param` | committed in `Θ`: entry `(r, c)` is `θ[pos(r, c)]` | `theta`, or `theta-supp` with a support |
| `"w"` | `pieces`; optional `support`, `param` | committed in `W`: entry `(r, c)` is `w[pos(r, c)]` | `w`, or `w-supp` with a support |
| `"public"` | `rule`, `first`, `count`, `stride` | built by the verifier from the token ids (below) | `public` |

- **`support`** (committed factors only; PROTOCOL.md §3.5.3, PROTOCOL.md §4.8): `{"rule": "tril", "d": 0}`. The support of
  `tril(d)` is `{(r, c): c ≤ r + d}` in the factor's own indices (`(i, k)` for a left factor,
  `(k, j)` for a right one); the factor is `0` outside it, whatever the oracle holds there, and its
  claim vector covers the support only (PROTOCOL.md §4.5, §4.6). `d` is signed, with `−R ≤ d ≤ C`, and the support
  must not be the whole rectangle (`d ≤ C − 2`; the whole rectangle has one encoding, no
  support). **Only `tril` is implemented**; `triu`, `row-intervals` and `col-intervals` (PROTOCOL.md §3.5.3)
  are refused by the loader until a circuit needs them. Bound: item 3, the tag `w-supp` or
  `theta-supp`, the placement as for an unsupported factor, then the rule name `tril`, then `d` as
  an `i64`. A factor without a support keeps the tags `theta`, `w` and the unsupported fields, so an
  instance without supports hashes as before.
- **`param`** (optional, not bound): the name of the model parameter the factor reads, for
  instance `"h.0.mlp.c_fc.weight"`. If the pin record has a layout table (§8), the loader checks
  that the placement is the recorded one (or its transpose). The compiler should always write it.
- **Public rules** (PROTOCOL.md §3.5.2, §4.8). The token list is `tokens.prompt` followed by the
  statement's reply ids (PROTOCOL.md §3.8). For an `R × C` factor:
  - `"onehot-rows"`: `count = R`; row `r` has one entry `1`, at column `stride·r + id[first + r]`.
    The embedding lookup is `onehot-rows` with `first = 0`, `count = T`, `stride = 0`, `C = 50257`.
  - `"onehot-cols"`: `count = C`; column `c` has one entry `1`, at row `stride·c + id[first + c]`.
    The selected logit is `onehot-cols` with `first` = the position of the first reply id in the
    token list, `count = n_dec`, `stride = 50257`, `R = n_dec·50257`.
  - Every other entry is `0`. Before the transcript the verifier checks that
    `first + count` is at most the length of the token list, that every id it reads is below
    `stride` when `stride > 0`, and that every entry lands inside the factor (`< C`, resp.
    `< R`). The entries are `0` and `1`, so the format check of PROTOCOL.md §3.5.2, §3.8 holds for them.
  - Bound: item 3, the tag `public`, the rule's name, then `first`, `count`, `stride`; the ids
    themselves once, in item 8.
- **The inner index:** `κ = max_p ⌈log₂ K_p⌉`, and `κ ≤ 32` is checked explicitly (PROTOCOL.md §3.11).
- **(A6^ty)** is checked per block: `K_p·R_X·R_W ≤ 2^58`, with `R = 2^{b_⋆−1−F_⋆}` for a
  committed factor (by its oracle, also with a support) and `1` for a one-hot factor.

## 6. Rounding blocks

```json
{"p": 0, "rows": [0, 32, 0, 3072, "row", 5, 0], "g": "37778931862957161709568",
 "bias": {"param": "h.0.mlp.c_fc.bias", "pieces": [[0, 1, 0, 3072, "row", 0, 2359296]]},
 "out": {"pieces": [[0, 32, 0, 3072, "row", 5, 768]]}}
```

Block `p`'s rounding rows are `(g_p·Y_{ij} + bias_j)·1 ≈ Ŷ_{ij}` (PROTOCOL.md §3.2–§3.6):

- `p`: the product block it reads. **There is exactly one rounding block per product block, in the
  order of `p`** (a choice of this format: every product entry is read by exactly one row).
- `rows`: one piece placing `[M_p] × [N_p]` in the row cube of the approximate structure, inside
  `[0, m)`. These rows are disjoint from every other rounding block's, and **the six explicit
  matrices have no entry in them** (PROTOCOL.md §3.6.1; with (S1) and (S2) this is how the format holds
  both rules: a product column is touched only by the descriptor, in `A`, and `B_r = e_{c_one}`).
- `g`: the numerator of `g_p = g/D_c`, a decimal string, an `i128` with `|g| ≤ 2^96` (PROTOCOL.md §4.8,
  and `N_X`). **The model's constant goes here** (PROTOCOL.md §3.6.1, PROTOCOL.md §3.6.1): `D_c/8` for `Q·Kᵀ`,
  `D_c/2` for the MLP projection, `D_c` for every other block; never a float product.
- `bias`: `null`, or a placement of a `1 × N_p` matrix in `Θ` (a vector `bias_j` at `pos(0, j)`;
  a contiguous vector at `offset` is the piece `[0, 1, 0, N, "row", 0, offset]`). Optional
  `param` as in §5.
- `out`: a placement of the `M_p × N_p` rounded output `Ŷ` in `W`.
- Bound: item 4: `p`, the row placement, `g` as an `i128`, a flag (`0` none, `1` a bias) and the
  bias placement, the `Ŷ` placement (§11).

## 7. Layout and public segments

- **Column kinds** (PROTOCOL.md §3.2–§3.6). `Θ` is the aligned subcube `[c*_θ·2^{k_θ}, (c*_θ+1)·2^{k_θ})`, `W`
  likewise; the product columns are the images of the block pieces; **every other column is
  public**, with value `0` unless it lies in a public segment. The kinds are disjoint.
- **Oracle blocks.** Every variable of an oracle is placed below its `n_used`; no matrix entry,
  factor, bias or output placement reaches a position at or past it (PROTOCOL.md §5.1.1). Positions in
  `[n_used, c·ℓ₁)` hold `0` (PROTOCOL.md §5.1.1, §5.2), and the prover's files have exactly `n_used` values.
- **Public segments** (`public`, in this order): `{"kind", "name", "col0", "len"}`, plus
  `"values"` for `in`.

| `kind` | values | bound (item 8) |
|---|---|---|
| `"one"` | the constant 1 (`D_g` over `D_g`); exactly one such segment, of length 1, at `c_one` | kind `one`, `col0`, `len`, value |
| `"in"` | `values`: decimal numerators over `D_g`, computed by whoever builds the instance, never by the prover | kind `in`, `col0`, `len`, values |
| `"out"` | claimed by the prover in `statement.bin` | kind `out`, `col0`, `len`, values |
| `"range"` | the range column `c_R` of a margin block (PROTOCOL.md §3.7; "Changes", 2026-12-16): one column of value `R_w = 2^{b_w−1}/D_x`, computed by the verifier; exactly one when the instance has the key `margin`, refused otherwise | kind `range`, `col0`, `len`, value |

  `name` is not bound. GPT-2 under v2 has the `one` segment only (PROTOCOL.md §3.8, §3.10: `out` is empty, the
  token ids are not values of `z`).
- **One encoding of the public values** (PROTOCOL.md §3.8, §4.8). The loader refuses
  segments that are empty, that overlap, that are not in strictly increasing order of `col0`, or
  that reach past the public columns (outside `[0, 2^k)`, or into `Θ`, `W` or a product column).
  **All-zero segments:** segments follow the layout, not the values. A segment the layout has is
  listed whatever its values, including when they are all `0`; a public column outside every
  segment is `0` and is not listed. So the list is fixed by the instance, never by a statement.
- **Format check** (PROTOCOL.md §3.5.2, §3.8), before the transcript: every public value `a/D_g` has
  `|a| ≤ 2^24·D_g`, the verifier's own `in` included.

## 8. The weight oracle

`"theta"` is one of:

- `{"dummy": true}`: the dummy oracle of PROTOCOL.md §3.9 (4096 zeros, `b_θ = 8`, `D_θ = D_x`,
  `k_θ = 12`, the witness oracle's split), with the pinned dummy `cm`. Then `b_theta` must be 8,
  `F_theta = F_x`, and `layout.theta` must be `k = 12`, `n_used = 4096`.
- `{"pin": PATH}`: the pin record, a JSON file (a path relative to the instance directory, or
  absolute). For GPT-2 it is the store's own record, `<store>/cm.json` (written by
  `theta-commit`); for a micro-benchmark it is `theta_cm.json` next to the instance, written by `ni-v2-theta`
  from `theta.bin`. The loader reads:
  - `cm`: 64 hex digits. **Bound: item 9.** The verifier never takes `cm` from the prover.
  - `params`: `oracle = "theta"`, `b`, `n_used`, `k`, `f_bits`, `theta_split` and the shape
    derived from them. The loader re-derives the shape from the five inputs and refuses the record
    unless it equals `params` (as the store's `store::open` does), and unless `b = b_theta`,
    `f_bits = F_theta`, `k = layout.theta.k`, `n_used = layout.theta.n_used`. Bound:
    `serialize(params)` (the `θ` BitZ block: `b`, `n_used`, `θ_split`, `r₁`, `r₂`, `c`, the
    Ligerito shape) and items 6, 7.
  - `layout` (optional): the store's explicit layout table (`matrices[].{name, pieces}`,
    `vectors[].{name, offset, len}`). Not bound. Used to check `param` names (§5, §6).

**How the weight layout refers to the store's rule.** The positions of `Θ` are the positions of the
committed vector: position `x` of the block is position `x` of the store. So every `Θ` placement
of a GPT-2 instance (the weight factors, the biases, and the explicit `Θ` columns that LayerNorm's
`γ`, `β` and `wpe` occupy) must address the parameter where the store's `layout_rule` put it, which
`cm.json` → `layout` lists explicitly:

- a matrix stored as `M[d][o]` (`d` its 768 index) has the pieces
  `[0, 512, 0, N, "row", 9, base]` and `[512, 768, 0, N, "row", 8, 2·N_tot + base]` with
  `r = d`, `c = o`. A factor whose row index is `d` (`c_attn`, `attn.c_proj`, `c_fc`, and the
  LM head's `wteᵀ`) uses them as they are; a factor whose row index is `o` (MLP `c_proj`, the
  lookup's `wte`) uses them transposed: `[0, N, 0, 512, "col", 9, base]` and
  `[0, N, 512, 768, "col", 8, 2·N_tot + base]`;
- a vector at `offset` (a bias, a LayerNorm gain or bias, a row of `wpe`) occupies
  `[offset, offset + len)`.

The layout rule's text (`layout_rule` in `cm.json`) is not bound: it is the record that lets
anyone recompute `cm` from the published weights (PROTOCOL.md §5.2). What binds the weights is `cm`
(item 9) together with `b_θ`, `D_θ` and the shape (items 6, 7, `serialize(params)`), and what
binds which weights the circuit reads is the placements (items 1, 3, 4).

**A micro-benchmark's weights** (`theta.bin`, §10) are committed by `ni-v2-theta <instance dir>`,
which reads `instance.json` and `theta.bin`, commits with the parameters `(b_theta, n_used, k,
F_theta, θ_split)` (the split is the instance's `theta_split`), and writes `theta_cm.json` with
`cm`, `params`, the SHA-256 of `theta.bin`, and `theta_layout.json` copied in as `layout`.

## 9. Token ids and the statement

- **The token list** is the prompt's ids, then the claimed reply's ids (PROTOCOL.md §3.8).
  `tokens.prompt` is the verifier's input; `tokens.reply_len` is how many reply ids a statement
  must claim. Both lists are bound in item 8 (a count, then the ids as `u64`), so a public rule's
  `first` indexes into their concatenation.
- **`statement.bin`** is v2's file: `SBS2`, `u32` version 2, the public values (`u32`
  count, then `i128` numerators over `D_g`, segment after segment in the order of `public`), the
  prompt's ids (`u32` count, `u64` each), the reply's ids (likewise). The verifier refuses, before
  the transcript, a statement whose length differs from the instance's, whose constant is not
  `D_g`, whose `in` values or prompt ids differ from its own, whose reply has another length than
  `reply_len`, or that fails the format check or a public rule's range check (§5).

## 10. The prover's files

| file | layout | content |
|---|---|---|
| `witness.bin` | `SV2W`, `u32` 1, `u32` `F_x`, `u32` `b_w`, `u64` `n` (= `n_w^used`), then `lo[n]` `u64`, `hi[n]` `i64` | `f[x]`, the witness integers on `D_x`, `|f| < 2^{b_w−1}`, for `x < n_w^used`. Masked positions of a supported factor: `0` recommended (PROTOCOL.md §4.9); any value in range is accepted. |
| `theta.bin` | `SV2T`, `u32` 1, `u32` `F_θ`, `u32` `b_θ`, `u64` `n` (= `n_θ^used`), then `lo[n]`, `hi[n]` | `t[x]`, the weights on `D_θ`. Micro-benchmarks only; a GPT-2 prover maps the store instead. |
| `statement.bin` | §9 | the claimed public values and token ids |

The product values `Y` are not in any file: the prover computes them from the factors. The
executor computes every committed value directly on `D_x` (the v2 executor, `ni-v2-witness`); one rounding per value.

## 11. `H(instance)`, byte for byte

`H(instance) = SHA-256(F("instance-v2") ‖ F(item 1) ‖ … ‖ F(item 9))`, where `F(x)` is `x`'s
length as a `u64` followed by `x`. Each item is a concatenation of fields `F(·)`; an integer is a
`u64` (8 bytes), an `i128` 16 bytes, an `i64` 8 bytes, a string its UTF-8 bytes. This is the
encoding of PROTOCOL.md §4.8 with items 2–5 filled in:

| item | fields |
|---|---|
| 1 | the six matrix digests `A, B, C, Aex, Bex, Cex`, each `SHA-256(F("matrix-v2") ‖ F(label) ‖ F(rows) ‖ F(2^k) ‖ F(nnz) ‖ F(entries))`, an entry being `row u64 ‖ col u64 ‖ numerator i128`, canonical order |
| 1b | the templates, only when the instance has them: §14.2 |
| 2 | `F(0)` (no §3.1 block) |
| 3 | `F(P)`; per block `p = 0 … P−1`: `F(M) F(K) F(N)`, then the left factor, the right factor, then the block's placement |
| 4 | `F(number of rounding blocks)`; per block: `F(p)`, the row placement, `F(g as i128)`, `F(0)` or `F(1)` and then the bias placement, the `Ŷ` placement |
| 5 | `F(κ)` |
| 6 | `F(k) F(c*_θ) F(k_θ) F(n_θ^used) F(c*_w) F(k_w) F(n_w^used) F(c_one)` |
| 7 | `F(F_x) F(F_θ) F(F_c) F(b_w) F(b_θ)`, then `ε`'s numerator and denominator in lowest terms, each `F(len u32 ‖ sign byte ‖ magnitude)` (v1's integer encoding) |
| 8 | `F(number of segments)`; per segment `F(kind) F(col0) F(len) F(values as i128s)`; then `F(number of prompt ids) F(ids as u64s)`, then the same for the reply |
| 9 | `F(cm)` |

with

- a **placement**: `F(number of pieces)`, then per piece `F(i0) F(i1) F(j0) F(j1) F(inner) F(a)
  F(base)`, `inner` being `0` for row and `1` for col;
- a **committed factor without support**: `F("theta")` or `F("w")`, then its placement;
- a **committed factor with support**: `F("theta-supp")` or `F("w-supp")`, its placement,
  `F("tril")`, `F(d as i64)`;
- a **public factor**: `F("public") F(rule name) F(first) F(count) F(stride)`.

`serialize(params)` is PROTOCOL.md §6.1's (`params-v2` and Π_IOR's fields, then the `θ` BitZ block,
then the `w` block). Both were checked against an independent Python implementation of this section.

## 12. What the loader checks, in order

All of these run before the transcript starts, in prover and verifier alike; any failure is a
refusal with a message naming the field.

1. **Parse.** Tags and version; every key known and every required key present; integers in
   range for their type (`g` and the `in` values fit an `i128`); `inner` is `row` or `col`; kinds
   and rule names are known (`theta`, `w`, `public`; `onehot-rows`, `onehot-cols`; `tril`). The templates:
   P1 to P6 of §14.3.
2. **Matrix files.** Magic, version, label, `rows` equal to `structures`, every `row < rows`,
   every `col < 2^k`; canonical form. Skipped when the templates leave no remainder.
3. **Weight pin.** As §8; the dummy's parameters, or the record's re-derived shape and `cm`.
4. **`assert_parameters()`** (PROTOCOL.md §3.11):
   - sizes `m, m_ex, n ≤ 2^32`, `s ≥ 1`, `κ ≤ 32` (explicit), `kappa` equal to the recomputed
     `κ`;
   - `N_X ≤ 2^96` over every numerator of the six matrices, every `g`, and `D_c` itself when a
     rounding block exists (its `1`s); `F_c ≤ 103`; `b_w, b_θ ≤ 128`; `r_0 ≤ 58`; (A6^ty) per
     block; the dummy's width (PROTOCOL.md §3.9);
   - the oracle blocks are aligned subcubes, disjoint;
   - public segments as §7;
   - every placement: pieces inside the matrix, `inner` extent `≤ 2^a`, rectangles that
     partition the matrix, injective, inside its range (§4);
   - product blocks: one piece covering `[M] × [N]`; product columns disjoint from `Θ`, `W`, the
     public segments and each other;
   - the explicit matrices: columns inside the cube, on no oracle position at or past `n_used`,
     on **no product column** (S1);
   - rounding blocks: one per product block, in order; rows inside `[0, m)`, disjoint between
     blocks, with **no explicit entry** in any of the six matrices (S1, S2; PROTOCOL.md §3.6.1); bias `1 × N_p`
     in `Θ`; `Ŷ` `M_p × N_p` in `W`;
   - supports: on committed factors only; rule `tril`; `−R ≤ d ≤ C`; not the whole rectangle;
   - public rules: `count` equals `R` (`onehot-rows`) or `C` (`onehot-cols`); `first + count` at
     most `len(prompt) + reply_len`;
   - the templates, after everything else in this list: T1 to T7 of §14.3;
   - `param` names against the pin record's layout table, when both exist (T8 for a template's).
5. **The error budget** of PROTOCOL.md §6.8 (every row `≤ 2^{−100}` after grinding).
6. **The statement** (§9), with the format check and the token ranges.

**What the loader cannot check** (the compiler's duty, checked by its tests):
- **PROTOCOL.md §3.3:** a position inside a factor's placement that the model fixes
  to `0` is forced by an exact row or lies outside the factor's support; one that the model fixes
  to a nonzero constant is forced by an exact row.
- **The class of a row:** a row may be exact only if its honest residual is `0` on every input
  (PROTOCOL.md §1.1, §3.3); a census of the exact rows on the v2 witness checks it on samples.
- That the weights the placements address are the parameters the model means (the `param` check
  helps when the names are written).

## 13. What the compiler emits for GPT-2

- **`Θ`** is the store: `layout.theta = {k: 27, n_used: 124439808}` and `theta.pin` its
  `cm.json`; every `Θ` placement from the store's layout table (§8), with `param` names.
- **Weight matmuls:** a product block with the left factor in `W` token-minor
  (`[0, T, 0, K, "row", μ, base]`, `μ = ⌈log₂ T⌉`), the right factor in `Θ` in two pieces, the
  block token-minor in the column cube, and a rounding block with the bias, `g = D_c` (or `D_c/2`
  for the MLP projection, which reads `m` and not `0.5·m`).
- **`Q·Kᵀ`:** both factors in `W` (sub-matrices of `c_attn`'s `Ŷ`, `Kᵀ` read with `inner`
  exchanged), `g = D_c/8`.
- **`A·V`:** left factor `P_h` (`T × T`) in `W`, token-minor, **with the support
  `{"rule": "tril", "d": 0}`**; right factor `V_h` in `W`; `g = D_c`; the rounded output placed in
  `c_proj`'s window. The masked positions `P[i, k]`, `k > i`, stay allocated (PROTOCOL.md §4.9), hold `f = 0`,
  and have **no** exact row. Behind a flag (`--forms a6`), the form of PROTOCOL.md §3.3: no support, and one
  exact row `P[i, k]·1 = 0` per masked entry (`A^ex` the column, `B^ex` the constant, `C^ex`
  empty); at seq-32 the two exports differ by 71,424 exact rows and in their digests.
- **Embedding lookup:** `onehot-rows` (`first = 0`, `count = T`, `stride = 0`, `K = 50257`) times
  `wte` (transposed pieces), rounding block with `g = D_c`, no bias, `Ŷ` in `W`.
- **LM head:** `wteᵀ` as right factor (the pieces as stored), `Ŷ` (the logits) **decision-major**:
  `[0, n_dec, 0, 50257, "col", 16, base]` (PROTOCOL.md §3.7, §3.10).
- **Selected logit:** `M = 1`, `K = n_dec·50257`, `N = n_dec`; the left factor the logits read as
  `1 × K` with one piece per decision position `p`: `[0, 1, p·50257, (p+1)·50257, "col", 16,
  base + p]`; the right factor `onehot-cols` (`first = len(prompt)`, `count = n_dec`,
  `stride = 50257`); rounding block `g = D_c`, no bias, `u` in `W`. `tokens.reply_len = n_dec`.
- **Public:** the `one` segment only; `out` empty (PROTOCOL.md §3.8, §3.10).

## 14. Templates

An instance can describe the entries of the six matrices by **templates** instead of listing them: a
template states the rows of one gadget once, for a symbolic element, with the indices it repeats over
and the address of every row and column. GPT-2 has 98 templates. The verifier evaluates them in closed
form and never writes out the entries. PROTOCOL.md specifies them: the meaning in §3.12, the checks in
§3.11, the evaluation in §4.7.5 and the digest item in §4.8; this section gives the file form and the bytes. **An instance without the key `templates` is read, hashed and proved exactly as
the sections above say.**

### 14.1 The key `templates`

```json
"templates": {
 "remainder": "none",
 "list": [
  {"name": "/h.0/attn/Softmax", "axes": [12], "pair": {"R": 8, "C": 8, "d": 0, "inner": "row"},
   "rows": [
    {"name": "softmax input link", "structure": "approx", "at": {"mode": "packed", "B": 24608, "strided": [[0, 36]]}},
    {"name": "scale factor sum", "structure": "approx", "at": {"mode": "digits", "B": 28928, "strided": [], "digits": [[1, 0], [0, 3]]}}],
   "cols": [
    {"name": "/h.0/attn/MatMul_output_0", "space": "w", "at": {"mode": "packed", "B": 49184, "strided": [[0, 36]]}},
    {"name": "1", "space": "one"}],
   "entries": [["B", 0, 1, "37778931862957161709568"], ["C", 0, 0, "37778931862957161709568"]]}]}
```

(Two of the row kinds and two of the column kinds of one template, GPT-2 as 5 + 3.)

| key | meaning | bound (item 1b) |
|---|---|---|
| `remainder` | `"none"`: the six explicit matrices have no entry, and no matrix file is opened. `"files"`: the entries outside the templates are in `A.bin` … `Cex.bin` (§3) | no; item 1 is |
| `list` | the templates, at least one | the count and the order |
| `name` (of a template, a row kind, a column kind) | for messages; optional | no |
| `axes` | the extents `N_a ≥ 1` of the template's axes | yes |
| `pair` | `null`, or `R`, `C`, `d` and `inner` (`"row"` or `"col"`): two more coordinates `i ∈ [R]` and `j ∈ [C]`, with the support `{(i, j) : j ≤ i + d}`. The key is required | yes |
| `rows` | the row kinds: `structure` (`"approx"` or `"exact"`) and the address `at` | yes |
| `cols` | the column kinds: `space` (`"w"`, `"theta"` or `"one"`) and, for the first two, the address `at` in that oracle's block | yes |
| `cols[].param` | optional, `theta` only: the model parameter (a vector) that the kind reads, checked against the pin record | no |
| `entries` | the local entries `[matrix, row kind, column kind, g]`: `"A"`, `"B"` or `"C"`, two indices into `rows` and `cols`, and the numerator `g` over `D_c`, a decimal string | yes |

- **A coordinate is a number:** the index of an axis, or, with `n` axes, `n` for `i` and `n + 1` for `j`.
- **The matrix is `A`, `B` or `C` for an exact row too:** the row kind's `structure` says whether it is
  `A` or `Aex`.
- Unknown keys are refused at every level.

**An address** gives a position for every value of its coordinates. It has a base `B`, a list
`strided` of pairs `[coordinate, λ]`, and one of two modes:

| `mode` | further key | position at the index `t` |
|---|---|---|
| `"digits"` | `digits`, a list of pairs `[coordinate, p]`, possibly empty | `B + Σ λ·t_coordinate + Σ 2^p·t_coordinate` |
| `"packed"` | none | `B + Σ λ·t_coordinate + δ(i, j)` |

`δ(i, j)` is the position that `dyadic-tril(R, C, d, inner, tau = 0, B = 0)` gives ("Changes",
2026-12-19), with the pair's four parameters.

**The meaning of a local entry** `[M, r, c, g]`. Take every value of the coordinates that the address
of `r` or the address of `c` reads, each coordinate once; when `i` and `j` are both read, only those with
`j ≤ i + d`. For each, the matrix `M` of `r`'s structure has the entry `g/D_c`
- in the row that `r`'s address gives,
- in the column `c*_⋆·2^{k_⋆}` + (the position that `c`'s address gives), `⋆` being `w` or `theta`, or in the
  column `c_one` for the space `one`.

So one local entry can be a row that reads one value, a sum over an axis or over the keys of a query,
or one value read by many rows. **The six matrices are the remainder plus the local entries of all
templates.** The checks of §14.3 ensure that no position is written twice.

### 14.2 Item 1b, byte for byte

A framed item of its own between items 1 and 2 of §11, present only when the key `templates` is. The
fields are framed as in §11: `F(x)` is the length of `x` as a `u64`, then `x`; an integer is a `u64`, `d` an
`i64`, `g` an `i128`, all little-endian.

```
F("templates-v1") F(number of templates)
per template:
  F(number of axes)          per axis:         F(N_a)
  F(0)   or   F(1) F(R) F(C) F(d as i64) F(inner)                         inner: 0 row, 1 col
  F(number of row kinds)     per row kind:     F(structure) address       structure: 0 approx, 1 exact
  F(number of column kinds)  per column kind:  F("w") address   or   F("theta") address   or   F("one")
  F(number of entries)       per entry:        F(matrix) F(row kind) F(column kind) F(g as i128)
                                                                          matrix: 0 A, 1 B, 2 C
address:
  F(mode) F(B) F(number of strided coordinates)  per pair:  F(coordinate) F(λ)      mode: 0 digits, 1 packed
  then, in the mode digits only,
  F(number of digits)                            per pair:  F(coordinate) F(p)
```

- **Item 1** then has the six digests of the remainder's lists, with the row counts `m` and `m_ex`. With
  `"none"` they are the digests of six lists with no entry, so `"none"` and `"files"` with six empty files are
  the same statement.
- **Size for GPT-2:** 417,928 bytes, and 417,816 with a reply of one token. An independent Python
  implementation gives the same bytes.
- **Templates and explicit files of the same matrices are two statements** with two digests: a proof for
  one is rejected for the other.

### 14.3 The refusals, in order

All come before the transcript, in the prover and the verifier.

**While the file is parsed** (§12 step 1), template by template:

| | refused |
|---|---|
| P1 | an unknown or missing key, a value of the wrong type or out of its type's range |
| P2 | an empty `list` |
| P3 | a `remainder` other than `"none"` and `"files"` |
| P4 | an unknown `structure`, `space`, `mode`, `inner` or matrix |
| P5 | `at` on a kind of space `one`, or missing on another; `digits` in the mode `packed`, or missing in the mode `digits`; `param` on a kind that is not `theta` |
| P6 | a numerator that is not a decimal `i128` |

**At the end of `assert_parameters()`** (§12 step 4), after every other check in it. Each group runs over
all templates before the next group starts. The width of an address is `s` for a row (`2^s` is the padded
number of rows), `k_w` or `k_θ` for a column.

| | rule |
|---|---|
| T1 shape | every extent is at least 1; the pair has `d = 0` (no other `d` is implemented), a support that is not the whole rectangle and has at most `2^32` entries; every coordinate exists and occurs once in an address; `i` and `j` are never strided; the strided coordinates are in increasing order, with `λ ≥ 1`; the shifts are strictly increasing and below the width; the mode `packed` needs a pair; at most one column kind of space `one`; at least one entry; the entries' kinds exist; the entries are strictly sorted by (matrix, row kind, column kind); `g ≠ 0` and `\|g\| ≤ 2^96` |
| T2 limits | the two implementation limits of §14.4 |
| T3 no carry | for every value of the strided coordinates, with `b = B + Σ λ·t`. Digits: `b` is below `2^width`, and for each digit, whose field reaches from its shift to the next digit's shift (the last one's to the width), the field's value in `b` plus the coordinate's extent is at most 2 to the field's length. Packed: `b` is a multiple of `2^{a_max}` (the largest `a` of the rule's pieces) and `b` plus the size of the support is at most `2^width` |
| T4 injective | in increasing order of `λ`, each strided coordinate of extent at least 2 has a `λ` of at least the span of what precedes it. The span starts at `1 + Σ 2^p·(N − 1)` over the digits (packed: the size of the support) and grows by `λ·(N − 1)` |
| T5 ranges | the largest row is below `m` (`m_ex` for an exact kind); the largest position is below `n_w^used` or `n_θ^used` |
| T6 rows | in each structure, the ranges of all row kinds of all templates are disjoint, and none contains a rounding row, a margin row, or a row in which the remainder has an entry |
| T7 columns | in one template, the ranges of the column kinds of one space are disjoint; none of space `w` contains a margin value |

**After `assert_parameters()`**, with the other `param` checks and when the pin record has a layout table:

| | rule |
|---|---|
| T8 parameters | a kind with a `param` starts at that vector's offset and stays inside its run |

- A **range** is the interval from the smallest to the largest value of an address over all values of its
  coordinates, so it also reserves the gaps between the values. For an address in the mode `digits` that
  reads both `i` and `j`, it is taken over all of `[R] × [C]`.
- All sums and products are computed in 128 bits with overflow checks: a base or a stride near `2^64` is
  refused, never wrapped.
- **What the loader cannot check** (the generator's duty): that a kind addresses the tensor that the gadget
  means.

### 14.4 The two implementation limits

| limit | on |
|---|---|
| `2^20` | the number of values of the strided coordinates of one address |
| `2^36` | an upper bound on the multiplications of the verifier's evaluation of all templates |

- Checked in this order, before the loops they bound. They are not part of the statement or of the digest.
- **The bound**, with `w = max(s, k)`: two multiplications per local entry, plus, for every distinct pair of
  a row kind and a column kind that has an entry, the number of values of the coordinates strided in
  either address, times
  - `20·w` if both addresses are packed;
  - `4·s` for a packed row and the column `one`;
  - `J·(f·(20·w + 1) + s + k)` otherwise, `f` being the number of other coordinates that the two addresses
    read, and `J` the number of pieces of the pair's rule if `i` and `j` are both among them, else 1.
- GPT-2 with 1,024 tokens needs 1,024 and 2,401,720,020 (about `2^31.2`).
- **Not counted:** cutting a pair's support into the pieces of its rule, which the checks and every evaluation do once per
  template with a pair, so a description of very many templates, each with a large pair, costs time that neither
  limit bounds.

### 14.5 What the generator emits for GPT-2

`python3 -m script.generate` (`circuit/v3/`, docs/OPTIONS.md) writes `instance.json` with `"remainder": "none"`,
and no matrix file. The other keys are the ones the compiler writes for the packed form of §13.

- **Templates,** in this order: per layer `ln_1`, `ln_1/output`, `Softmax`, `ln_2`, `ln_2/output`, `Div`, `Erf`, `Mul`,
  then `ln_f` and `ln_f/output`. In all 584 row kinds, 1,118 column kinds and 2,754 local entries.
- **`W`:** every value keeps the range that the compiler gives it; inside some ranges the order changes. With
  `T` tokens, `μ = log₂ T` and `λ = T(T+1)/2`, a value indexed by a feature `d` and a token `t` is at
  `(base + d)·2^μ + t`, one per head `h` and kept pair `(i, j)` at `B + λ·h + δ(i, j)`, one per head and query
  `i` at `(base + h)·2^μ + i`.
- **Rows:** one range per row kind, in the same forms, node after node. The output rows of the last
  LayerNorm are at `(base + d)·2^ν + r`, with `2^ν` the length of the reply, or at `B + 768·r + d` when that
  length is not a power of two. A coordinate of extent 1 is left out.
- So the matrices are the compiler's up to a permutation of rows and of positions in `W`, and the two
  instances are two statements.
- `T` must be a power of two from 2 to 1,024.

## 15. `exec.json`, version 2

The generator's inputs for the executor `ni-v2-witness`: `exec/primary_model.onnx` and `exec/exec.json`.
Neither is bound, and the prover and the verifier read neither. Version 1, with the file
`witness_map.bin`, is what the compiler writes ("Changes", 2026-12-16); the executor reads both.

| key | meaning |
|---|---|
| `format`, `version` | `"spain-v2-exec"`, `2` |
| `model` | a label |
| `n_exec`, `n_exec_executor` | the number of values with and without the derived ones |
| `n_w_used` | `n_w^used` |
| `inputs`, `tokens`, `input_file` | the model's inputs, as in version 1 |
| `outputs` | the model's outputs in its order: `name`, `kind` (`"primary"`: every output is committed), **`len`** and **`place`** |
| `derived` | the values computed from the outputs (the selected logits, the margin values), as in version 1, each with **`place`**; their length is `count` |
| `onehot_first` | the softmax indicators, as in version 1 |

**`place`** is the rule that gives the position in `W` of the value with index `e` of that tensor. It replaces
`witness_map.bin`, which would take 22 GB at 1,024 tokens.

| `rule` | further keys | position |
|---|---|---|
| `seq` | `base` | `base + e` |
| `tm` | `base`, `rows`, `cols`, `a` | `e = r·cols + c`: `base + c·2^a + r` |
| `dm` | `base`, `rows`, `cols`, `a` | `e = r·cols + c`: `base + r·2^a + c` |
| `window` | `base`, `heads`, `rows`, `cols`, `a` | `e = (h·rows + i)·cols + j`: `base + (h·cols + j)·2^a + i` |
| `ptril` | `base`, `heads`, `n`, `stride`, `inner` | `e = (h·n + i)·n + j`: `base + stride·h + δ(i, j)`; none for `j > i` |

**The executor refuses:** another version; lengths that do not add up to `n_exec`; a length that is not its
rule's; a rule that puts two values on one position; a range past `n_w^used`; two ranges that meet; and, at
run time, an output whose length is not `len`. The reference executor (`--executor reference`) reads
`witness_map.bin` in both versions; the generator writes that file with `--map-file`.

## Changes

**2026-12-16 (the loader).** Two clarifications; nothing that a
writer of the format has to do differently, and no bound byte changes.
- §5, supports: the loader also reads a key `intervals` (a list of `[lo, hi]` pairs) in a support
  whose rule is `row-intervals` or `col-intervals`, only so that such a support is refused by the
  rule's name ("not implemented") rather than as an unknown key. Both rules stay refused.
- §8, `ni-v2-theta`: the SHA-256 of `theta.bin` in `theta_cm.json` is the one the writer of the
  instance records in `theta_layout.json` (key `theta_bin_sha256`), copied
  in with the rest of that file. `ni-v2-theta` does not compute it itself (the `ni` crate has no
  plain SHA-256), and without `theta_layout.json` the record has none. The verifier reads neither.

**2026-12-16 (the compiler).** One clarification of §1 and §10; nothing the loader reads
changes, no bound byte changes, and the loader still accepts the earlier micro-benchmarks with
their digests and proofs.
- §1, the executor's inputs. A compiled instance directory also holds `exec`, a link to the
  export's `exec/` directory: `primary_model.onnx` (the model in v2 form, with the weights `cm`
  denotes), `witness_map.bin` (`SV2X`, `u32` 1, `u64` the number of values the executor lists plus
  the derived ones, `u64` `n_w^used`, then one `i64` per value: its position in `W`, or `−1` for a
  value that is computed and not committed), `exec.json` (the outputs in order, the inputs, the
  derived values: the selected logits) and, for a micro-benchmark, `input.f64`. They are written
  by the compiler and read by the executor `ni-v2-witness`, which writes `witness.bin` and
  `statement.bin` (§10). The verifier and the prover read none of them, and none is bound.
- §10, the v2 executor is a separate binary, not a flag inside the executor v1 runs,
  so that nothing v1 runs changes. It rounds each binary128 value once to `D_x`, half to even.

**2026-12-16 (the margin block).** One optional key of `instance.json`, one public segment
kind and one digest item, for the margin block (PROTOCOL.md §3.7, §3.11, §4.7.4, §4.8). **An
instance without the key `margin` is read, hashed and proved exactly as before** (nine digest
items, no `range` segment): earlier instances keep their digests and their proof bytes.

- §2, a new optional key `margin` (bound: item 4b):

  ```json
  "margin": {"n_dec": 16, "V": 50257, "p": 338, "T": "73786976294838206464",
             "rows":   [0, 16, 0, 50257, "row", 4, 230976],
             "logits": [0, 16, 0, 50257, "col", 16, 423],
             "u":      {"pieces": [[0, 1, 0, 16, "row", 0, 28770304]]},
             "values": [0, 16, 0, 50257, "row", 4, 1798145],
             "c_R": 1}
  ```

  (GPT-2 as 16 + 16 at `T = 2^−9`, an export's `gpt2-v6-16x16/F47/instance.json`:
  `a_T = 2^−9·2^75 = 2^66`.)

  | field | meaning |
  |---|---|
  | `n_dec`, `V` | the number of decisions and the vocabulary size |
  | `p` | the index of the selected-logit block (§13): `M = 1`, `K = n_dec·V`, `N = n_dec`, left factor in `W`, right factor `onehot-cols` with `count = n_dec`, `stride = V` |
  | `T` | `a_T = T·D_c`, a decimal string (an `i128`); `0 < a_T ≤ N_X`, `T` a multiple of `1/D_x` |
  | `rows` | **one piece** placing `[n_dec] × [V]` in the row cube of the **exact** structure, inside `[0, m_ex)`: the margin rows. The six explicit matrices have no entry in them (they are zero rows of the explicit lists, PROTOCOL.md §3.7 item 6); `structures.exact_rows` counts them |
  | `logits` | one piece placing `[n_dec] × [V]` in `W`: the selected-logit block's left factor read as `n_dec × V` (decision-major, `inner = col`, `a = 16`) |
  | `u` | the placement of `u` (`1 × n_dec`) in `W`: that block's rounding output |
  | `values` | one piece placing the margin values `v_{p,k}` in `W`, below `n_w^used`; no explicit entry, no factor and no rounding output is on them (PROTOCOL.md §3.7 item 3) |
  | `c_R` | the range column, a public column |

  Row `(p, k)` reads `u_p − z_{p,k} − T·[k ≠ y_p] − R_w = v_{p,k}` exactly (PROTOCOL.md §3.7), with `y_p` the
  reply id the block's rule reads (`id[first + p]`) and `R_w = 2^{b_w−1}/D_x`. The verifier adds
  the block's part of `Ã^ex, B̃^ex, C̃^ex` at `(α, β)` in closed form (PROTOCOL.md §4.7.4) and never expands it.
  **What the compiler writes** (a choice the protocol leaves open: each piece may have its own
  `inner` and `a`): `rows` and `values` token-minor, `inner = row`, `a = ⌈log₂ n_dec⌉`, with no gap
  when `n_dec` is a power of two; the rows after the explicit exact rows of the form, aligned;
  the values after every other value of `W`.
- §7, the public segment kind `range` (it was reserved): `{"kind": "range", "name": "R_w",
  "col0": c_R, "len": 1}`, exactly one when the instance has a margin block and none otherwise,
  listed in the order of `col0` like every segment. Its value is **the verifier's own**,
  `R_w = 2^{b_w−1}/D_x`, the numerator `2^{b_w−1+F_g−F_x}` over `D_g`; the statement carries it
  like the constant `1`, and a statement with another value there is refused before the
  transcript. It passes the format check of PROTOCOL.md §3.8 with equality at `b_w = F_x + 25`. Bound:
  item 8 (kind `range`, `col0`, `len`, the value), as every segment is; the verifier's `ℓ_pub(β)`
  sums it with the other public values.
- §9, `statement.bin`: the public values gain that one value (segment after segment in the order
  of `public`). Nothing else changes.
- §11, **item 4b**, after item 4 and only when the instance has a margin block (PROTOCOL.md §4.8), every field
  framed as in items 3 and 4:
  `F("margin-range-v1") F(n_dec) F(V) F(p) F(a_T as i128)`, the row piece, the logits' piece, the
  placement of `u`, the margin values' piece, then `F(c_R) F(R_w's numerator over D_g as i128)`.
  A piece is written as a placement of one piece (the count `1`, then its seven fields), as the
  block and row placements of items 3 and 4 are. The reply is hashed once, in item 8.
  It was checked against an independent Python implementation.
- §12, `assert_parameters()` also checks (PROTOCOL.md §3.11): `b_w ≤ F_x + 25`; `0 < a_T ≤ N_X` and `T` a
  multiple of `1/D_x`; block `p` is a selected-logit block; `logits` equals its left factor read as
  `n_dec × V`, `u` its rounding output; the three `n_dec × V` pieces are well formed and inside
  their ranges; the margin values meet no factor's placement and no rounding output, and no
  explicit entry is on them or on `c_R`; no explicit entry is in a margin row; `c_R` is the one
  `range` segment. An implementation limit: `b_w ≤ 124` with a margin block.
- §13, **several reply tokens** (`n + n` tokens fed as one pass; PROTOCOL.md §3.10, §3.11).
  The lookup reads every fed token: `onehot-rows` with `first = 0`, `count = T` (`T = 2n`).
  `tokens.prompt` holds the prompt's `n` ids and `tokens.reply_len = n`; the fed tokens are the
  token list's first `T` entries (the prompt's ids, then the reply's, which the statement claims).
  The LM head reads `ln_f`'s `y` at the decision rows `n − 1 … 2n − 2` only (`M = n`), so decision
  `p` reads the logits of position `len(prompt) − 1 + p`; the selected logit's rule is
  `onehot-cols` with `first = len(prompt)`, `count = n`. The last fed position's output is read by
  nothing. A one-decision instance is the case where
  the reply's id is not fed: `tokens.prompt` holds all `T` fed ids and `first = T`.
- §1, the executor's inputs: `exec.json`'s `derived` list may hold, after the selected logits, the
  margin values (`kind: "margin"`: their executor range, `n_dec`, `vocab`, the logits' and `u`'s
  ranges). `ni-v2-witness --reply id,id,…` gives the claimed reply, which a model that feeds reply
  tokens needs. Not bound, and read by neither the prover nor the verifier.

**2026-12-17 (the margin block's checks).** Three more checks of a margin block in
§12; nothing a writer of the format has to do differently (the compiler already writes what they
ask), no bound byte changes, and every export keeps its digest and its proof bytes.
- §12, `assert_parameters()` also checks, in the margin block's checks (PROTOCOL.md §3.7 item 2,
  §3.11):
  - the selected-logit block's rounding block has `g = 1` (`g`'s numerator `= D_c`) and no bias;
  - its rule's `first` is `len(tokens.prompt)`: the margin rows read the reply;
  - `n_dec = tokens.reply_len`: one decision per reply id.
- `T > ε` is not checked (left to the reader of the statement; see the next entry). The verifier's
  JSON line has `margin_T` on every verdict, accept and reject: `T`, `T/ε` and `T_gt_eps`, exact.
- §10, the executor: when it refuses a reply (exit code 3), it also removes a `witness.bin` and a
  `statement.bin` that an earlier run left in that instance directory.

**2026-12-17 (`T > ε`).** One more check of a margin
block in §12, and the compile's record of `T` may be per parameter set; no bound byte of an existing
instance changes, and every export of `T = 2^−9` keeps its digest and its proof bytes.
- §12, `assert_parameters()` also refuses `T ≤ ε` for the instance's own `ε` (PROTOCOL.md §3.11),
  exactly: `a_T·den(ε) > num(ε)·D_c` must hold. The note of the previous entry ("`T > ε` is not checked")
  no longer applies; `margin_T.T_gt_eps` is then `true` on every verdict of a loaded instance.
- One `T` per parameter set (PROTOCOL.md §0.4): each instance directory's `margin.T` is its
  own, as it always could be. The compiler's `--margin-t` also takes `47:2^-12,63:2^-13` (one `T`
  per `F_x`); `compile.json`'s `margin.T`, `T_float` and `T_over_eps` are then maps from `F_x`, with
  `T_per_parameter_set: true`. The single form writes what it wrote before. The compiler
  refuses `T ≤ ε` too.

**2026-12-19 (packed triangles and supported rounding blocks).** New, optional
forms of a factor's placement and of a rounding block (PROTOCOL.md §3.4.2, §3.5.4, §3.6.2, §3.6.3,
§3.11). **An instance without them is read, hashed and proved exactly as before**: no new key is
required, no bound byte of an existing instance changes, and every export and pinned proof keeps
its bytes. The compiler writes
the new forms only with `--packed-tril`.

- **§4, a placement by the rule `dyadic-tril`** (a *packed* placement). In `instance.json` it is
  the object

  ```json
  {"rule": "dyadic-tril", "R": 32, "C": 32, "d": 0, "inner": "row", "tau": 0, "B": 196736}
  ```

  It places the support `tril(d) = {(r, c) : c ≤ r + d}` of an `R × C` matrix with no gap, at the
  positions `[B, B + |S|)`. **No piece is in the file.** The loader generates the pieces from the
  six parameters with the normative code of PROTOCOL.md §3.4.2 (Rust `DyadicTril::pieces`, Python
  `circuit/v2/packed.py`): each has the form of this section with inner extent exactly `2^a`, they
  are disjoint and cover exactly the support, sorted by decreasing `a`, each at the next free
  position. An entry off the support has no position. So §4's sentence "the rectangles of the
  pieces partition `[R] × [C]`, … below `n_⋆^used` … (the **whole** rectangle, also for a factor
  with a support)" holds for a placement by pieces; a packed placement covers its support, and its
  image `[B, B + |S|)` is what lies in the range. Bound: the six parameters (§11), never the
  pieces. Allowed in three places only: a committed factor, and the rows and the `Ŷ` of a supported
  rounding block.
- **§5, a packed factor** (PROTOCOL.md §3.5.4): `{"kind": "w", "packed": RULE}` (or `"theta"`), in place of
  `pieces`, with **no** `support` key: its support is the rule's set, and it is `0` off it. Its
  dimensions are the rule's `R × C`. The digest tag is `w-packed` or `theta-packed`. A factor with
  `support` and whole `pieces` (PROTOCOL.md §3.5.3) stays allowed and keeps its bytes. `param` on a packed `Θ`
  factor is checked against the pin record like any other and so never matches (the store's
  placements are whole): the compiler writes packed factors in `W` only.
- **§6, a supported rounding block** (PROTOCOL.md §3.6.2): the key `support`, `{"rule": "tril", "d": 0}`,
  before `rows`. The block then has a row `(g_p·Y_ij + bias_j)·1 ≈ Ŷ_ij` for `(i, j)` in the support
  only; off it there is no row and no `Ŷ` value is read. Its rows and its `Ŷ` are each placed in
  one of two ways:
  - packed: `"rows": {"packed": RULE}` in the row cube of the approximate structure, and
    `"out": {"packed": RULE}` in `W`, each with `(R, C, d) = (M_p, N_p, d)` and `tau = 0`; if both
    are packed they have the same `inner` and differ only in `B`;
  - whole, as before: `"rows"` one piece of `[M_p] × [N_p]`, `"out": {"pieces": […]}`. The row
    indices of entries off the support are then zero rows (no explicit entry may be in them, as for
    every row of the piece), and the `Ŷ` positions off it are read by no row.

  §6's sentence "`rows`: one piece placing `[M_p] × [N_p]`" and "there is exactly one rounding block
  per product block …: every product entry is read by exactly one row" become: one rounding block
  per product block, **covering the block's support** (the whole rectangle without one); a product
  entry off the support is read by no row. **The product block itself stays whole** (§5's `block`,
  one piece on `[M] × [N]`; PROTOCOL.md §3.6.3): its entries off the support are product columns that no row
  reads. `bias` is as before (a placement by pieces in `Θ`). Example (GPT-2 as 16 + 16, head 0 of
  layer 0, an export's `gpt2-v6-16x16-h-p/F47/instance.json`):

  ```json
  {"p": 2, "support": {"rule": "tril", "d": 0},
   "rows": {"packed": {"rule": "dyadic-tril", "R": 32, "C": 32, "d": 0, "inner": "row", "tau": 0, "B": 21006464}},
   "g": "4722366482869645213696", "bias": null,
   "out": {"packed": {"rule": "dyadic-tril", "R": 32, "C": 32, "d": 0, "inner": "row", "tau": 0, "B": 196736}}}
  ```

- **§11, the digest** (PROTOCOL.md §4.8; it follows this
  section's conventions, every field `F(·)`, integers `u64`, `d` an `i64`, `inner` as a piece
  encodes it):
  - **the rule's parameters**: `F(R) F(C) F(d as i64) F(inner) F(tau) F(B)`;
  - **a packed factor** (item 3): `F("w-packed")` or `F("theta-packed")`, `F("dyadic-tril")`, the
    rule's parameters;
  - **a supported rounding block** (item 4): `F("rounding-supp") F(p) F("tril") F(d as i64)`, the
    row placement, `F(g as i128)`, `F(0)` or `F(1)` and then the bias placement as before, the `Ŷ`
    placement; each of the two placements is a kind and its fields: `F("pieces")` and the placement
    of §11 (the number of pieces, then the pieces), or `F("dyadic-tril")` and the rule's
    parameters.

  A factor that starts with `theta`, `w`, `public`, `theta-supp` or `w-supp` and a rounding block
  that starts with `F(p)` (8 bytes, against the tag's 13) keep their bytes. A supported block with
  whole placements and the same block with packed ones are two statements with two digests.
  The new encodings were checked against an independent Python implementation.
- **§12, what the loader checks** (PROTOCOL.md §3.11; all before the transcript):
  - parse: the rule's name is `dyadic-tril` (anything else is refused as an unknown rule), `tau` is
    0 or 1, its support has at most `2^32` entries and is not empty, `B` is a multiple of
    `2^{a_max}` (`a_max` the largest `a` of its pieces; `T/2` for a square with `T = 2^t`, `d = 0`);
    a factor has `pieces` or `packed`, not both; a public factor has neither; a bias and the margin
    block's `u` are placements by pieces;
  - every packed placement: `−R < d ≤ C − 2` (neither empty nor the whole rectangle: the whole
    rectangle keeps its one encoding), the rule's `(R, C)` equal to the matrix's dimensions, the
    image `[B, B + |S|)` inside its range (below `n_⋆^used` for a factor or a `Ŷ`, below `m` for
    rows); **`tau = 1` and `d ≠ 0` are refused** (the rule is implemented for them, their use is
    not; GPT-2 needs neither);
  - a packed factor carries no `support`;
  - a supported rounding block: the support's `d` in PROTOCOL.md §3.11's range and not the whole rectangle
    (`d ≤ N_p − 2`); a packed placement's `d` equal to the support's; packed rows and a packed `Ŷ`
    with the same `(R, C, d, inner)`; a packed placement on a rounding block without `support` is
    refused; its rows join the other rounding rows in the checks "disjoint between blocks" and
    "no explicit entry";
  - the margin block's selected-logit block is neither packed nor supported (PROTOCOL.md §7).

  What the loader cannot check is unchanged, with one more duty of the compiler: no explicit row
  and no other factor may be meant to read an entry that a packed placement leaves out (the
  compiler asserts that no explicit entry and no factor names a value without a position).
- **§10, the prover's files**: `witness.bin` has `n_w^used` values as before; a masked entry of a
  packed `Ŷ` or `P` has no position, so nothing is written for it. `exec/witness_map.bin` maps the
  executor's value to `−1` there (as for the masked entries of a softmax gadget's internal tensors).
- **§13, what the compiler emits for GPT-2 with `--packed-tril`** (PROTOCOL.md §3.10, §4.9; only with `--forms tril`):
  - **`Q·Kᵀ`**: the product block and both factors as before; its rounding block with
    `support = tril(0)`, the rows `{"packed": dyadic-tril(T, T, 0, "row", 0, B_rows)}` at the next
    multiple of `2^{a_max}` after the rows before it, and `Ŷ` `{"packed": dyadic-tril(T, T, 0,
    "row", 0, B)}` in `W`; the 12 heads of a layer back to back (no gap when `T` is a power of two);
  - **`A·V`**: the left factor `P_h` as `{"kind": "w", "packed": dyadic-tril(T, T, 0, "row", 0, B)}`,
    no `support`; everything else as before. PROTOCOL.md §3.3's rows are not staged (a packed `P` has no
    masked position);
  - per head and layer `T(T−1)/2` approximate rows and `T(T−1)` committed values fewer than the
    `tril(0)` form: 71,424 rows and 142,848 values at `T = 32`, 290,304 and 580,608 at `T = 64`.
    `compile.json` gains the key `packed_tril` (absent without the flag).

**2026-12-20 (the compact canonical matrix files and the shape record).** Two new
kinds of file, in a **shape directory** of their own (not in the instance directory), for a
verifier and a prover that stream the matrices (PROTOCOL.md, "Implementation choices"; §3.8).
**Nothing in the instance directory changes, and no bound byte changes**: `H(instance)` and
`serialize(params)` are byte for byte the memory path's, every proof verifies as before, and
`ni-verify --matrices memory` reads and does what it did. Written by `ni-v2-shape`
(`nizk/ni/src/v2/stream.rs`); read by `ni-verify --matrices stream --shape <shape dir>` (and by
`ni-prove`, which streams them the same way).

- **The shape directory:** `A.cmat`, `B.cmat`, `C.cmat`, `Aex.cmat`, `Bex.cmat`, `Cex.cmat` and
  `shape.json`. `ni-v2-shape --instance <instance dir> --out <shape dir>` makes it from the
  instance directory's `instance.json`, its pin record and its six matrix files (§3), once per
  shape. The stream verifier reads, per proof, `instance.json` and the pin record from the instance
  directory, the seven files of the shape directory, and `statement.bin` and `proof.bin` from the
  proof's directory; **it never opens the six `.bin` files**. One shape directory serves every
  instance directory whose matrix files and frame (below) are the same: the F47 and F63 directories
  of an export, and its `-h` and `-a13` retargets.

- **A compact file `<label>.cmat`** holds one matrix in the loader's canonical form (§3: rows in
  order, within a row the columns strictly increasing, no zero entry, duplicates summed), little-endian:

  | offset | field |
  |---|---|
  | 0 | magic `SV2C` (4 bytes) |
  | 4 | version, `u32` = 1 |
  | 8 | label, 8 bytes ASCII, zero-padded (`A` … `Cex`) |
  | 16 | `rows` `u64` (the structure's row count) |
  | 24 | `width` `u64` (`2^k`) |
  | 32 | `nnz` `u64` (canonical entries) |
  | 40 | `chunk_rows_log` `u32` (= 16) |
  | 44 | `idx_width` `u32`: 1, 2 or 16 |
  | 48 | `dict_len` `u64` |
  | 56 | `n_chunks` `u64` = `⌈rows / 2^16⌉` |
  | 64 | `body_len` `u64` |
  | 72 | zero to offset 128 |
  | 128 | the body: the rows `0 … rows − 1` in order; chunk `i` is rows `[i·2^16, (i+1)·2^16)` |
  | 128 + `body_len` | the chunk table: per chunk its body offset and the entries before it, `u64` each |
  | then | the dictionary: `dict_len` numerators, `i128` each (16 bytes) |

  - **A row** is its length (one byte up to 254; else the byte 255 and a `u32`, used for 255 and
    more only) and its entries, each a `u32` column and its coefficient: a `u8` index into the
    dictionary (`idx_width` 1), a `u16` index (2), or the numerator itself as an `i128` (16, no
    dictionary). An empty row is the one byte 0.
  - **Canonical, so deterministic:** the dictionary lists the numerators in the order they first
    occur in the canonical entries, and `idx_width` is the least that holds the distinct
    numerators (256 for 1, 65,536 for 2). The file is a function of the canonical matrix, its
    label, its row count and its width.
  - The chunks of the six files cover the same rows (the same `2^16` rows per chunk in every file),
    and each chunk decodes on its own.
  - **The file's digest** is the plain SHA-256 of all its bytes in file order. A reader checks the
    header (magic, version, label, reserved bytes zero, `n_chunks`, the index width's dictionary
    bound), the length (`128 + body_len + 16·(n_chunks + dict_len)` exactly: a truncated or an
    extended file is refused when it is opened), the chunk table (from 0, increasing, ending at
    `body_len` and `nnz`), the dictionary (no zero, no repeat), and while decoding every row's
    length encoding, every chunk's bytes and entry count, every column (increasing, and inside the
    `eq(β, ·)` table that the record's column span sizes) and every index (inside the dictionary).
  - Size: 5 bytes per entry and 1 per row at `idx_width` 1, which every GPT-2 export has: 34
    distinct numerators over the six matrices.

- **The shape record `shape.json`** (JSON, keys in sorted order as `ni-v2-shape` writes them):
  `format` (`"spain-v2-shape"`), `version` (1), `what`, `k`, `width`, `structures`
  (`approx_rows`, `exact_rows`), `max_abs` (a decimal string: the largest `|numerator|` of the six),
  `max_col` (one past the largest column any matrix names), `chunk_rows_log`, `frame_sha256`,
  `frame` (counts, for the reader only), `matrices` (six objects in the order `A` … `Cex`: `label`,
  `rows`, `nnz`, `digest`, `file`, `bytes`, `sha256`, `idx_width`, `dict_len`, `n_chunks`,
  `source_bytes`), and `record_sha256`.
  - `digest` is the matrix's digest of item 1 of `H(instance)` (§11: `matrix-v2`, the label, the
    rows, the width, the entry count, the canonical entries), computed by `ni-v2-shape` from the
    compact file's decoded entries. `sha256` and `bytes` are the compact file's.
  - `record_sha256` is the SHA-256 of the file's bytes with that field's 64 hex digits written as
    `0`: **any changed byte of the record refuses it.** The record holds no path and no time, so
    the same shape gives the same record from any of its instance directories.
  - A record exists only for matrices that passed the matrix checks against its frame: the tool
    writes nothing when a check fails.

- **The frame** of the matrix checks: everything the matrix checks of §12 read besides the
  matrices. `SHA-256(F("matrix-frame-v1") ‖ F(fields))` with the fields `k`, `m`, `m_ex`, `Θ`'s
  and `W`'s `c_star`, `k`, `n_used` (`u64` each), then three lists of runs `(start, length)`, each
  as its count and its pairs (`u64`): the product columns, the rounding rows of the approximate
  structure (every rounding block's row placement, packed or by pieces), and then `0`, or `1` and
  the margin block's rows (of the exact structure), `c_R`, and its values' positions in `W`. The
  runs are sorted with adjacent runs merged, so the frame depends on the sets only.

- **§12 in stream mode,** per proof, before the transcript: step 1 (parse) and step 3 (the weight
  pin) as before; step 2 becomes the record (its own digest, its form) and the six compact files'
  headers, lengths, chunk tables and dictionaries against it; step 4 is the descriptor part of
  `assert_parameters()` (every check but the matrix checks; `N_X` on the record's `max_abs`), then
  the record against the instance: `k`, the width, `m`, `m_ex` and every matrix's row count, and the
  frame's digest (another frame is "a record of another shape"); steps 5 and 6 as before. **The
  matrix checks** (the loader's of step 2 and `assert_parameters()`'s: `N_X`, no explicit entry in a
  rounding or a margin row, every column inside the cube, on no unused oracle position, on no
  product column, on no margin value and not `c_R`) **ran once, in `ni-v2-shape`**, on the decoded
  compact files against the frame, with `assert_parameters()`'s messages. At the final claims the
  six files are streamed once; each file's SHA-256, computed in that pass, must be the record's
  before any of the six values is compared with the proof's: a value is used only once its file is
  known to be the record's.

**2026-12-23 (templates).** One optional key of `instance.json`, one digest item and a second version of
`exec.json`. **An instance without the key `templates` keeps every byte:** its digest, its proofs, its files.
- §14 is new: the key `templates`, item 1b, the refusals and their order, the two implementation limits,
  and what the generator emits. §15 is new: `exec.json`, version 2.
- §1, §2, §3, §11 and §12 point to them.
- §12, a correction: the loader reads the weight pin (step 3) before the matrix files (step 2). It always
  did; the order only decides which message a file with two faults gives.
- The shape directory ("Changes", 2026-12-20): an instance with templates has none. `ni-v2-shape`, `--matrices
  stream` and `--shape` refuse it.
