import { unified } from "@astrojs/markdown-remark";
import starlight from "@astrojs/starlight";
import { defineConfig } from "astro/config";
import rehypeKatex from "rehype-katex";
import remarkMath from "remark-math";
import starlightLinksValidator from "starlight-links-validator";

const repo = "https://github.com/OpenLabAIVerification/approximate-inference-proofs";
const site = "https://openlabaiverification.github.io";
const base = "/approximate-inference-proofs";
const image = `${site}${base}/social.png`;

export default defineConfig({
  site,
  base,
  trailingSlash: "always",
  markdown: {
    processor: unified({
      remarkPlugins: [remarkMath],
      rehypePlugins: [[rehypeKatex, { strict: "error", throwOnError: true }]],
    }),
  },
  integrations: [
    starlight({
      title: "Approximate inference proofs",
      description: "A non-interactive proof that a reply is GPT-2's greedy reply to a prompt, under committed weights.",
      logo: { src: "./src/assets/mark.svg", alt: "" },
      favicon: "/favicon.svg",
      components: { Hero: "./src/components/Hero.astro" },
      social: [{ icon: "github", label: "GitHub", href: repo }],
      editLink: { baseUrl: `${repo}/edit/main/website/` },
      lastUpdated: false,
      customCss: [
        "@fontsource-variable/schibsted-grotesk",
        "@fontsource/commit-mono/400.css",
        "katex/dist/katex.min.css",
        "./src/styles/theme.css",
      ],
      expressiveCode: {
        themes: ["github-dark-default", "github-light-default"],
        styleOverrides: { borderRadius: "6px", frames: { shadowColor: "transparent" } },
      },
      head: [
        { tag: "meta", attrs: { property: "og:image", content: image } },
        { tag: "meta", attrs: { name: "twitter:image", content: image } },
      ],
      sidebar: [
        { label: "Quickstart", slug: "quickstart" },
        {
          label: "How it works",
          items: [
            { slug: "what-is-proved" },
            { slug: "circuit" },
            { slug: "protocol" },
            { slug: "sum-check" },
            { slug: "commitment" },
            { slug: "soundness" },
          ],
        },
        { label: "Results", slug: "results" },
        {
          label: "Reference",
          items: [
            { slug: "reference/protocol" },
            { slug: "reference/format" },
            { slug: "reference/options" },
            { slug: "reference/build" },
            { label: "Protocol note (PDF)", link: "/protocol_rom.pdf" },
          ],
        },
      ],
      plugins: [starlightLinksValidator({ exclude: ["**/protocol_rom.pdf"] })],
    }),
  ],
});
