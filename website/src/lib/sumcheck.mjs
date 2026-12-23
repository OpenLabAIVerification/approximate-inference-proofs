// A toy sum-check over the integers modulo 101: eight values, three rounds. The real protocol uses
// 128-bit primes and polynomials of higher degree. The field is small here so that cheating
// sometimes works and can be counted.
export const P = 101;
export const ROUNDS = 3;

/** @param {number} x */
const mod = (x) => ((x % P) + P) % P;

/**
 * Runs one proof. A cheating prover adds 1 to the sum and hides the error as well as it can.
 * @param {number[]} values
 * @param {number[]} challenges
 */
export function run(values, challenges, cheat = false) {
  const sum = mod(values.reduce((a, b) => a + b, 0) + (cheat ? 1 : 0));
  let table = values;
  let claim = sum;
  let error = cheat ? 1 : 0;
  const rounds = challenges.map((r) => {
    const even = table.filter((_, i) => i % 2 === 0);
    const odd = table.filter((_, i) => i % 2 === 1);
    const h0 = mod(even.reduce((a, b) => a + b, 0));
    // The error goes on h(1), so the check h(0) + h(1) = claim passes. It vanishes only at r = 0.
    const h1 = mod(odd.reduce((a, b) => a + b, 0) + error);
    const next = mod(h0 + r * (h1 - h0));
    const round = { table, claim, h0, h1, r, next, passes: mod(h0 + h1) === claim };
    table = even.map((v, i) => mod(v + r * (odd[i] - v)));
    claim = next;
    error = mod(error * r);
    return round;
  });
  return { sum, rounds, value: table[0], claim, accepted: rounds.every((x) => x.passes) && table[0] === claim };
}

/** @param {number} n */
export const draw = (n) => Array.from(crypto.getRandomValues(new Uint32Array(n)), (x) => x % P);
