import assert from "node:assert/strict";
import { test } from "node:test";
import { bound } from "../src/lib/bound.mjs";
import { P, run } from "../src/lib/sumcheck.mjs";

const values = [3, 14, 15, 92, 65, 35, 89, 79];

test("an honest sum-check is accepted", () => {
  assert.ok(run(values, [5, 0, 77]).accepted);
  assert.ok(run(values, [100, 42, 1]).accepted);
});

test("a cheating one passes every round and is caught at the end, unless a challenge is 0", () => {
  const { rounds, accepted } = run(values, [5, 9, 77], true);
  assert.ok(rounds.every((r) => r.passes) && !accepted);
  let accepts = 0;
  for (let a = 0; a < P; a++) for (let b = 0; b < P; b++) for (let c = 0; c < P; c++) accepts += run(values, [a, b, c], true).accepted;
  assert.equal(accepts, P ** 3 - (P - 1) ** 3);
});

test("the bound matches docs/PROTOCOL.md section 2.1", () => {
  assert.ok(Math.abs(bound(64) - -36) < 0.001);
  assert.ok(bound(0) < -88.9);
});
