// The soundness bound of docs/PROTOCOL.md section 2.1, as log2, at log2 of the number of hash queries.
const KAPPA = -100; // largest error of a round, after grinding
const T_STAR = 2 ** 11; // rounds with a challenge: an upper bound
const H_THETA = 2 ** 25 - 1; // hashes that compute the weight commitment
const N_V = 19695; // hashes of one verification, at 32 + 32 tokens

/** @param {number} log2Queries */
export function bound(log2Queries) {
  const queries = 2 ** log2Queries;
  const n = H_THETA + queries + N_V;
  return Math.log2((queries + T_STAR) * 2 ** KAPPA + (3 * n * n + n) / 2 ** 257);
}
