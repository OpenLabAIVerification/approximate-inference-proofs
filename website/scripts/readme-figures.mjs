// Draws the README's figures from the site's data, one file per GitHub theme: pnpm figures
import { mkdir, readFile, writeFile } from "node:fs/promises";

const data = async (name) => JSON.parse(await readFile(new URL(`../src/data/${name}.json`, import.meta.url), "utf8"));
const run = (await data("results")).runs.at(-1);
const { rows } = await data("circuit");
const total = Object.values(rows).reduce((a, b) => a + b, 0);

const THEMES = {
  light: { ink: "#101716", soft: "#55625f", rule: "#c3cbc9", mark: "#8a9694", prover: "#e8590c", proverInk: "#a83c00", verifier: "#008f83", verifierInk: "#00695f" },
  dark: { ink: "#f3f7f6", soft: "#93a09d", rule: "#3a4644", mark: "#6b7876", prover: "#e5672a", proverInk: "#ff9a66", verifier: "#14a89a", verifierInk: "#4fd1c3" },
};
const FONT = "-apple-system, BlinkMacSystemFont, 'Segoe UI', Helvetica, Arial, sans-serif";
const WIDTH = 880;

const text = (x, y, content, { fill, size = 16, weight = 400, anchor = "start" }) =>
  `<text x="${x}" y="${y}" fill="${fill}" font-size="${size}" font-weight="${weight}" text-anchor="${anchor}">${content}</text>`;
const svg = (height, label, body) =>
  `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 ${WIDTH} ${height}" width="${WIDTH}" height="${height}" role="img" aria-label="${label}" font-family="${FONT}">\n${body.join("\n")}\n</svg>\n`;

function protocol(c) {
  const [left, right] = [150, WIDTH - 150];
  const steps = [
    [true, "Commitment to every value of the pass, and the total error"],
    [false, "A random 128-bit prime"],
    [true, "Sum-checks: 128.5 million equations become one random point"],
    [false, "A random number after every message"],
    [true, "Openings of the weights and of the pass, at that point"],
  ];
  const bottom = 32 + steps.length * 52;
  const body = [
    `<path d="M${left} 14V${bottom}" stroke="${c.prover}" stroke-width="3"/>`,
    `<path d="M${right} 14V${bottom}" stroke="${c.verifier}" stroke-width="3"/>`,
    text(left - 20, 34, "Prover", { fill: c.proverInk, size: 18, weight: 650, anchor: "end" }),
    text(left - 20, 56, "runs GPT-2", { fill: c.soft, size: 14, anchor: "end" }),
    text(right + 20, 34, "Verifier", { fill: c.verifierInk, size: 18, weight: 650 }),
    text(right + 20, 56, "does not", { fill: c.soft, size: 14 }),
    text(right + 20, bottom - 4, "Accept, or refuse", { fill: c.verifierInk, size: 15, weight: 650 }),
  ];
  steps.forEach(([sent, label], i) => {
    const y = 50 + i * 52;
    const [from, to, colour, back] = sent ? [left, right - 3, c.prover, -10] : [right, left + 3, c.verifier, 10];
    body.push(
      text(sent ? left + 20 : right - 20, y - 11, label, { fill: c.ink, size: 15.5, anchor: sent ? "start" : "end" }),
      `<path d="M${from} ${y}H${to + back / 2}" stroke="${colour}" stroke-width="2"/>`,
      `<path d="M${to} ${y}l${back} -5.5v11z" fill="${colour}"/>`,
    );
  });
  return svg(bottom + 12, "The prover sends commitments, sum-checks and openings; the verifier answers with random numbers and accepts or refuses.", body);
}

function bars(c, label, items) {
  const [x0, room] = [230, WIDTH - 230 - 130];
  const max = Math.max(...items.map((i) => i.value));
  const body = items.flatMap(({ name, note, value, shown, colour }, i) => {
    const y = 6 + i * 48;
    const w = Math.max(3, (room * value) / max);
    return [
      text(0, y + 17, name, { fill: c.ink, size: 16, weight: 600 }),
      text(0, y + 35, note, { fill: c.soft, size: 13 }),
      `<path d="M${x0} ${y + 8}h${w - 3}q3 0 3 3v16q0 3 -3 3h${3 - w}z" fill="${colour}"/>`,
      text(x0 + w + 12, y + 25, shown, { fill: c.ink, size: 16 }),
    ];
  });
  body.push(`<path d="M${x0 - 0.5} 6V${6 + items.length * 48 - 6}" stroke="${c.rule}"/>`);
  return svg(items.length * 48 + 6, label, body);
}

const FIGURES = {
  protocol,
  cost: (c) =>
    bars(c, `Proving takes ${run.steps.prover} seconds, verifying ${run.steps.verifier} seconds.`, [
      { name: "Prover", note: `${run.memory_gib.prover} GiB of memory`, value: run.steps.prover, shown: `${run.steps.prover} s`, colour: c.prover },
      { name: "Verifier", note: `${run.memory_gib.verifier.toFixed(2)} GiB of memory`, value: run.steps.verifier, shown: `${run.steps.verifier} s`, colour: c.verifier },
    ]),
  rows: (c) =>
    bars(
      c,
      "Rows of the circuit by kind of step: GELU takes two thirds.",
      [
        ["GELU", "error function, division, product", rows.gelu],
        ["Matrix products", "one rounding per output", rows.matrix_products],
        ["Softmax", "exponential, maximum, division", rows.softmax],
        ["LayerNorm", "mean, variance, square root", rows.layernorm],
        ["Margin", "reply token against 50,257 logits", rows.margin],
      ].map(([name, note, value]) => ({ name, note, value, shown: `${((100 * value) / total).toFixed(1)}%`, colour: c.mark })),
    ),
};

const out = new URL("../../docs/assets/", import.meta.url);
await mkdir(out, { recursive: true });
for (const [name, draw] of Object.entries(FIGURES))
  for (const [theme, colours] of Object.entries(THEMES)) await writeFile(new URL(`${name}-${theme}.svg`, out), draw(colours));
