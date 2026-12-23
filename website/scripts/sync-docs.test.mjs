import assert from "node:assert/strict";
import { test } from "node:test";
import { anchors, link, maths } from "./sync-docs.mjs";

const spec = "## §1. One\n\n```\n## §9. not a heading\n```\n\n### §1.2 Two `cm`\n";
const sections = { PROTOCOL: anchors(spec), FORMAT: anchors("## 3. The files\n"), BUILD: new Map(), OPTIONS: new Map() };
const spot = "/approximate-inference-proofs/reference";

test("numbered headings give anchors, fenced ones do not", () => {
  assert.deepEqual([...sections.PROTOCOL], [["1", "1-one"], ["1.2", "12-two-cm"]]);
});

test("a section reference links to its own document, or to the one it names", () => {
  assert.equal(link("PROTOCOL", "see §1.2.", sections), `see [§1.2](${spot}/protocol/#12-two-cm).`);
  assert.equal(
    link("PROTOCOL", "(`docs/FORMAT.md` §3) and §1", sections),
    `([\`FORMAT.md\`](${spot}/format/) [§3](${spot}/format/#3-the-files)) and [§1](${spot}/protocol/#1-one)`,
  );
});

test("code, headings, citations and unknown sections stay as they are", () => {
  for (const text of ["`§1`", "## §1. One", "[Lig, §1.2]", "§7.7", "```\n§1\n```"]) {
    assert.equal(link("PROTOCOL", text, sections), text);
  }
});

test("an interval is not a citation", () => {
  assert.match(link("PROTOCOL", "$[B, B + 1)$ (§1.2) $[0, 1]$", sections), /\[§1\.2\]\(/);
});

test("display maths gets its own lines, also in a list or a quote", () => {
  assert.equal(maths("$$a =\nb$$\n"), "$$\na =\nb\n$$\n\n");
  assert.equal(maths("> $$a$$\n"), "> $$\n> a\n> $$\n> \n");
  assert.equal(maths("## The digest $H(\\text{instance})$"), "## The digest H(instance)");
});
