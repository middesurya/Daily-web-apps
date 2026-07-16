# Daily-web-apps — build notes for Claude

This repo collects autonomous **daily webapp** builds. Each lives in its own folder
`daily-webapp-YYYY-MM-DD-<shortname>/`. House style: **self-contained interactive
"labs"** on frontier / niche science & AI topics — dependency-free single `index.html`,
Canvas 2D, dark theme, tabbed modules, real algorithms running client-side.

## Before building — avoid duplicates
Review `github.com/middesurya` first. The collection already covers a lot of frontier ML
(flow matching, optimizers/Muon, quantization/BitNet, circuit tracing, latent reasoning,
diffusion LMs, world models/JEPA, test-time training, gaussian splatting, KANs, Mamba/SSM,
hyperbolic/tropical/sheaf/geometric-algebra NN, alignment, protein LMs, memristors, photonic
NN, renormalization, hyperdimensional computing, mechanistic interpretability, and more).
Pick a **genuinely narrower, non-overlapping mechanism**, ideally tied to a current X /
Bay-Area trend.

## Conventions that work
- Single `index.html`, no build, no `fetch`, no external assets. Embed all data inline.
- `vercel.json` = `{"cleanUrls": true, ...}` with a couple of security headers. No catch-all rewrites.
- Seeded PRNG (mulberry32) so every panel is reproducible; expose a "new seed" control.
- Tab router: keep a `TABS` registry + `show(id)`. **Add a `hashchange` listener** — setting
  `location.hash` alone does NOT re-render, and back/forward nav breaks without it.
- Validate JS before commit: `node -e 'new Function(scriptText)'`.
- Smoke-test headlessly: Playwright (`/opt/node22/lib/node_modules/playwright`, chromium at
  `/opt/pw-browsers/chromium`) — click every tab/button, nudge sliders, assert **0 page errors**.
  Screenshot canvas tabs and actually look at them.

## Pitfalls hit
- **Scientific honesty beats a pretty curve.** If an interactive result contradicts the
  narrative (e.g. single-pass online delta rule dipping below Hebbian on a capacity sweep),
  fix the *model*, not the story — iterate to convergence for a "capacity ceiling" claim, and
  keep online single-pass dynamics in a separate, clearly-labeled panel.
- **Proxy blocks `gh`/`vercel` token auth** (TLS 403 / `fetch failed`). Ship via the GitHub
  MCP tools into the scoped repo/branch rather than minting a new repo when the environment
  is repo-scoped. Repo scope + designated branch (`claude/...`) override the skill's
  "create a new repo" step.

## Log
- 2026-05-31 `mechinterplab` — mechanistic interpretability.
- 2026-07-16 `fastweightlab` — delta rule, fast-weight programming & associative memory
  (linear attention → DeltaNet → Gated DeltaNet-2). Niche vs `tttlab`/`mambalab`: centers on
  the memory **write rule** itself.
