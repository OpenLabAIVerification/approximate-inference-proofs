// Copies docs/*.md into the site at every build, so the specification has one source. It adds the
// front matter Starlight needs and turns "§4.7.5" and "docs/FORMAT.md §14" into links.
import { copyFile, mkdir, readFile, writeFile } from "node:fs/promises";
import { fileURLToPath } from "node:url";
import GithubSlugger from "github-slugger";

const BASE = "/approximate-inference-proofs";
const REPO = "https://github.com/OpenLabAIVerification/approximate-inference-proofs";
const PAGES = {
  PROTOCOL: {
    title: "Protocol specification",
    description: "Every message, challenge, check, parameter and error term of the proof system.",
  },
  FORMAT: {
    title: "File formats",
    description: "The byte layouts of the instance, the matrices, the templates and the digest.",
  },
  OPTIONS: {
    title: "Options",
    description: "Every option and environment variable of the prover, the verifier and the tools.",
  },
  BUILD: {
    title: "Build and platforms",
    description: "Toolchain, builds, the smoke test, and what was checked.",
  },
};

const PROTECTED = /```[\s\S]*?```|\[[^\][]*\]\([^)]*\)|`[^`\n]*`|^#.*$|\[[A-Z][A-Za-z]+\d*,[^\]\n]*\]/gm;
const NAMED = /(`?)(?:docs\/)?(PROTOCOL|FORMAT|BUILD|OPTIONS)\.md\1((?:(?:\s+|,\s+|\s+and\s+)§[\d.]*\d)*)/g;

/** Section number ("4.7.5") to anchor, for every numbered heading. */
export function anchors(markdown) {
  const slugger = new GithubSlugger();
  const found = new Map();
  for (const [, , text] of withoutFences(markdown).matchAll(/^(#{2,6}) (.*)$/gm)) {
    const slug = slugger.slug(text.replace(/[`*]/g, ""));
    const number = text.match(/^§?(\d+(?:\.\d+)*)/)?.[1];
    if (number) found.set(number, slug);
  }
  return found;
}

const withoutFences = (markdown) => markdown.replace(/^```[\s\S]*?^```/gm, "");
const url = (page, anchor) => `${BASE}/reference/${page.toLowerCase()}/${anchor ? `#${anchor}` : ""}`;

/** Applies `edit` to the text outside the matches of `skip`. */
function outside(text, skip, edit) {
  let out = "";
  let last = 0;
  for (const match of text.matchAll(skip)) {
    out += edit(text.slice(last, match.index)) + match[0];
    last = match.index + match[0].length;
  }
  return out + edit(text.slice(last));
}

export function link(page, markdown, sections) {
  const section = (target, text) =>
    text.replace(/§(\d+(?:\.\d+)*)/g, (whole, number) => {
      const anchor = sections[target].get(number);
      return anchor ? `[${whole}](${url(target, anchor)})` : whole;
    });
  const named = outside(markdown, /```[\s\S]*?```|^#.*$/gm, (text) =>
    text.replace(NAMED, (whole, tick, target, refs) => {
      if (target === page && !refs) return whole;
      return `[${tick}${target}.md${tick}](${url(target)})${section(target, refs)}`;
    }),
  );
  return outside(named, PROTECTED, (text) => section(page, text));
}

/** remark-math needs each $$ on a line of its own, headings read better without TeX, and a long product must be able to wrap on a phone. */
export const maths = (markdown) =>
  markdown
    .replace(/^([ \t>]*)\$\$([^$]+)\$\$[ \t]*/gm, (_, indent, body) => `${indent}$$\n${indent}${body.trim()}\n${indent}$$\n${indent}`)
    .replaceAll("\\,", "\\,\\allowbreak ")
    .replace(/^#.*\$.*$/gm, (heading) =>
      heading.replace(/\\text\{(\w+)\}/g, "$1").replace("\\kappa^*", "κ*").replaceAll("$", ""),
    );

async function main() {
  const docs = new URL("../../docs/", import.meta.url);
  const out = new URL("../src/content/docs/reference/", import.meta.url);
  await mkdir(out, { recursive: true });
  const sources = {};
  for (const page of Object.keys(PAGES)) {
    sources[page] = maths(await readFile(new URL(`${page}.md`, docs), "utf8"));
  }
  const sections = Object.fromEntries(Object.entries(sources).map(([page, text]) => [page, anchors(text)]));
  for (const [page, { title, description }] of Object.entries(PAGES)) {
    const body = link(page, sources[page].replace(/^# .*\n/, ""), sections).replace(/^-{4,}$/gm, "");
    const front = [
      "---",
      `title: ${JSON.stringify(title)}`,
      `description: ${JSON.stringify(description)}`,
      `editUrl: ${REPO}/edit/main/docs/${page}.md`,
      "tableOfContents: { minHeadingLevel: 2, maxHeadingLevel: 3 }",
      "---",
      "",
    ].join("\n");
    await writeFile(new URL(`${page.toLowerCase()}.md`, out), front + body);
  }
  await copyFile(new URL("protocol_rom.pdf", docs), new URL("../public/protocol_rom.pdf", import.meta.url));
}

if (process.argv[1] === fileURLToPath(import.meta.url)) await main();
