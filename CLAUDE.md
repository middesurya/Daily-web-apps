# CLAUDE.md — Daily Webapp build notes

Accumulated patterns & pitfalls from building the daily webapps in this repo. Read before starting a new build.

## Idea selection
- **Scrape the GitHub profile FIRST** (`middesurya`, ~100+ repos) and map covered topics before picking. The collection is dominated by in-browser ML "Labs" (`*lab`) — do NOT rebuild a topic that exists (e.g. `difflmlab` = diffusion LMs, `mambalab`, `groklab`, `ctmlab`, superposition/mech-interp, flow matching…). Search names+descriptions for your candidate keyword to confirm it's untouched.
- Aim for **trending + breakthrough + narrow + scientifically deep + real in-browser computation**. Good hunting grounds: fresh 2025–2026 architecture papers (X / Bay Area AI discourse).

## Static single-file app rules (proven)
- One `index.html`, zero dependencies, embed all data inline as JS (never `fetch()`).
- `vercel.json` = `{"cleanUrls": true}` only. No catch-all rewrites.
- Validate every script block with `new Function(src)` before shipping.
- Deterministic RNG (`mulberry32`) for anything reproducible. (Browser code CAN use `Math.random`/`Date.now`/`requestAnimationFrame` freely — the ban on those is only inside Workflow-tool scripts, not app code.)

## In-browser autodiff / live-training labs (learned 2026-07-30, TokenFreeLab)
- **Allocate a gradient buffer on EVERY taped node, not just parameters.** If intermediate op-outputs lack a `.g`, the backward pass skips them and gradients are silently zero → loss won't move / diverges. This was a from-scratch-engine footgun that cost real time.
- **Gradient-check the engine offline** (`node`) against finite differences (matmul/CE, layernorm, attention) — should match to ~1e-12. Then assert models actually reduce loss before wiring UI.
- Keep models tiny (d≈24, 1 layer, seq≤40) and chunk training via `requestAnimationFrame` (a few steps/frame) so the UI stays live. Pause loops on tab switch to save CPU.
- Custom pooling/broadcast ops (`meanPool`, `broadcastPrevPatch`) need matching backward closures; test them inside the convergence run.

## DOM / rendering gotchas
- A `h()`/`createElement` **text node renders HTML entities literally** (`&lt;`, `&nbsp;`, `&amp;` show as raw text). Use real characters in text nodes; entities only work inside `innerHTML` (e.g. blurbs assigned via `innerHTML`).
- Unicode in the file (math symbols, ▲, ␣) makes `grep` report "binary" — use `grep -a`.

## Browser testing in this env
- Chromium is preinstalled (`PLAYWRIGHT_BROWSERS_PATH=/opt/pw-browsers`); `playwright` is a **global** module. Require it as CommonJS: `require(execSync('npm root -g') + '/playwright')` — ESM `import {chromium}` fails (no named exports). Do NOT run `playwright install`.
- Smoke test: load `file://…/index.html`, click every tab, assert `.mbody` built + canvases present, capture `pageerror`/`console.error`, and screenshot a couple modules to eyeball design.

## Scientific integrity
- If a demo promises **emergent** behavior, verify the emergence offline first. If it doesn't hold at toy scale (e.g. H-Net word-boundary discovery needs real scale), **reframe honestly** around what IS true (the mechanism) and show baselines (e.g. random-at-same-rate) rather than shipping an overclaim. Never hard-code a "result".

## Publish flow
- Repo name: `middesurya/daily-webapp-YYYY-MM-DD-[short-name]`, public, MIT, topics `daily-webapp ai-built claude-code`.
- Also commit into the `Daily-web-apps` repo on the assigned feature branch.
