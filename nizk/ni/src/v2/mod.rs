//! Protocol **v2** (docs/PROTOCOL.md), a second code path next to v1.
//! Nothing here is called by v1's `prover::prove` or `verifier::verify`, and no v1 function is
//! edited: the binaries reach this module through `--protocol v2`, the default.
//!
//! Π_IOR v2 with product blocks and Π_prod ([`prod`], on the placements of [`place`]), the public
//! supports, the weight oracle, and the instance files of
//! docs/FORMAT.md ([`format`]). Its parts:
//! - two R1CS structures over one assignment, the approximate rows and the exact rows (docs/PROTOCOL.md §1.1, §3.3);
//! - three grids `D_x`, `D_θ`, `D_c` and the scale `G = D_c²·D_g²` of the error (docs/PROTOCOL.md §3.1);
//! - the columns of `z` in four kinds: the weight block `Θ`, the witness block `W`, product blocks
//!   and public columns (docs/PROTOCOL.md §3.2–§3.6);
//! - the zero-check on the exact rows inside the first sum-check (docs/PROTOCOL.md §4.2–§4.4);
//! - two typed oracles, `θ` (or the dummy of docs/PROTOCOL.md §3.9) and `w`, each with its claim reduction
//!   and its BitZ opening (docs/PROTOCOL.md §4.5, §4.6, §5.3, §5.10, §5.11; `bitz::typed`);
//! - the tightened format check (docs/PROTOCOL.md §3.5.2, §3.8) and the error budget of docs/PROTOCOL.md §6.8.
//!
//! Layout of the code:
//! - [`instance`]: grids, layout, the two structures, `assert_parameters()`, the format check,
//!   `H(instance)` and `serialize(params)`; the loader from a v1 export and a class file.
//! - [`exact`]: the integer row sums over `G`, `S`, and the honest prover's exactness check.
//! - [`sumcheck`]: the first-stage polynomial ([`sumcheck::ZeroCheckPoly`]) and the degree-2 sum
//!   of products ([`sumcheck::ProdPoly`]) that the second sum-check, both claim reductions and
//!   the product sum-check use.
//! - [`claims`]: the offsets `ω_⋆`, `σ_⋆`, `ℓ_pub`, `c_0`; the claim lists, the batching `φ` and
//!   the claim reduction. [`claims::stage_prove`] and [`claims::stage_verify`] are the place
//!   after `ior/final` where Π_prod attaches.
//! - [`oracle`]: the pinned weight commitment and the prover's side of both oracles.
//! - [`prover`], [`verifier`], [`proof`], [`budget`], [`tamper`], [`cli`].
//! - [`margin`]: the margin block (docs/PROTOCOL.md §3.7): `n_dec·V` exact
//!   rows held as a descriptor, the range column `c_R`, digest item 4b, the verifier's closed form.
//!
//! Packed placements (docs/PROTOCOL.md §3.4.2, §3.5.4, §3.6.2): the placement rule `dyadic-tril`
//! ([`place::DyadicTril`]; a [`place::Placement`] with a `rule` is packed), packed factors and
//! supported rounding blocks ([`prod::RoundBlock::support`], [`prod::supported_eval`]). An instance
//! without them is read, hashed and proved as before.
//!
//! Streamed matrices: [`stream`], the compact canonical matrix files, the shape
//! record (item 1 of `H(instance)` and the matrix checks, once per shape) and the verifier's
//! streamed evaluation of the six matrices (`ni-verify --matrices stream --shape S`; `ni-v2-shape`
//! makes S). `--matrices memory` holds the matrices in memory instead.
//!
//! The lean prover: [`matsrc`], the six matrices as the lean prover ([`lean`], the default) reads them,
//! behind one source with three implementations: the instance's CSRs (`--matrices memory`), the
//! compact files of a shape record streamed in five passes (`ni-prove --matrices stream --shape S`),
//! with every proof byte unchanged, and [`matgen`], the rows made from an instance's templates (the
//! default for an instance with templates).

pub mod budget;
pub mod claims;
pub mod cli;
pub mod exact;
pub mod fast;
pub mod format;
pub mod instance;
pub mod lean;
// The lean prover's tests (beside its module, not at the end of the list).
#[cfg(test)]
mod tests_b4a;
// The lean prover's matrix stream (beside the lean prover's tests).
#[cfg(test)]
mod tests_b4ap;
pub mod margin;
pub mod matgen;
pub mod matsrc;
pub mod oracle;
pub mod place;
pub mod prod;
pub mod proof;
pub mod prover;
pub mod sonly;
pub mod stream;
pub mod sumcheck;
pub mod tamper;
pub mod template;
pub mod tmpl;
pub mod verifier;

#[cfg(test)]
mod tests;
#[cfg(test)]
mod tests_v3;
#[cfg(test)]
mod tests_v4;
#[cfg(test)]
mod tests_v5;
#[cfg(test)]
mod tests_v6;
#[cfg(test)]
mod tests_b1;
#[cfg(test)]
mod tests_b3;
#[cfg(test)]
mod tests_template;
#[cfg(test)]
mod tests_tmpl;
#[cfg(test)]
mod tests_tmpl_fuzz;
#[cfg(test)]
mod tests_matgen;
