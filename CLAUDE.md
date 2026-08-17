# CLAUDE.md — Daily Webapp build playbook & learnings

This repo hosts the daily-webapp series: one production-ready POC per day, discovered from trends and built end-to-end. Each build lives in its own `daily-webapp-YYYY-MM-DD-<name>/` directory and also gets a standalone public GitHub repo + Vercel deploy.

## Signature format

Most builds are **single-file, zero-dependency interactive science labs** (`index.html`, all logic/data inline, hand-written math, live in-browser computation). Six modules, each reproducing a *specific claim* from a real paper. Keep the simulations small so the mechanism stays legible.

## Before building: don't repeat yourself

Check `github.com/middesurya` first. ~60 "-lab" builds already exist (superposition, SAEs, Mamba, MoE, TTT, Muon, Hopfield, KAN, diffusion-LM, flow-matching, world models, and many more). Pick a **genuinely uncovered, narrow, recent** topic — ideally something trending on X / out of the Bay Area labs — and make sure it's distinct from, not a rehash of, adjacent existing labs.

## Hard-won build lessons (READ THESE)

1. **Canvas ignores CSS `var()`.** `ctx.strokeStyle = "var(--a)"` silently no-ops and every series draws in the same color. Use real hex/rgb strings for all canvas draw calls. `var()` is only valid in DOM/CSS.
2. **Verify the science, not just that it renders.** A chart that draws is not a chart that's correct. Prototype the exact numerical logic in **Node** (fast, deterministic) and confirm the headline claim holds (monotonic curves, gains in the right direction) *before* trusting the browser. This caught multiple "green but wrong" modules.
3. **Match the reference architecture exactly.** An associative memory (delta rule / Titans) has **no output bias** — adding one + a surprise-gated LR collapsed recall from 90% to 16%. A "harmless" extra parameter can break the dynamics. Give shared NN classes a `bias:false` mode.
4. **Headless rAF is throttled, ≠ stuck.** Animated modules look frozen at frame 1 in Playwright even when they run fine for a focused user. Distinguish real stalls from throttling with a frame counter + a synchronous Node ground-truth run. Do heavier work per frame so animations converge in few frames.
5. **Cut mechanisms that don't work rather than faking them.** If a demo can't be made to genuinely work in-browser (e.g. training a tanh-MLP associative memory by SGD in ~100 steps), remove it; keep only claims the computation actually supports.
6. **Static-app basics:** never `fetch()` local data — embed inline. `vercel.json` = `{"cleanUrls": true}` only (no catch-all rewrites). Validate JS with `node -e 'new Function(script)'` before commit. Remove dead code — a syntax error in unused code silently breaks everything.
7. **Auth/tooling:** `gh` and `vercel` may not be pre-installed. `vercel` installs via `npm i -g vercel`. GitHub can also be driven via the GitHub MCP tools + HTTPS git with a token. Playwright + Chromium are pre-installed at `/opt/pw-browsers/chromium` (global module; import via absolute path in ESM, or set `NODE_PATH` for CJS). Use HTTPS git remotes.

## Ship checklist

- [ ] `index.html` (self-contained), `vercel.json`, `README.md`, `SPEC.md`, `BUILD_REPORT.md`, `LICENSE` (MIT)
- [ ] JS syntax validated; all modules pass a headless Playwright smoke test with no console/page errors
- [ ] Every numeric claim cross-checked in Node
- [ ] Commit to the designated feature branch and push
- [ ] Standalone public repo `middesurya/daily-webapp-YYYY-MM-DD-<name>` + topics `daily-webapp`, `ai-built`, `claude-code`
- [ ] Vercel production deploy (`vercel --yes --prod --token "$VERCEL_TOKEN"`)

## Build log

- **2026-08-17 — NestedLearnLab**: Nested Learning & the HOPE architecture (Google Research, NeurIPS 2025). 6 modules: optimizers-as-memory, Continuum Memory System, test-time memory, catastrophic forgetting, nested levels/HOPE, recall benchmark. Surfaced the canvas-`var()`, bias-vs-surprise-gating, and headless-rAF lessons above.
- **2026-05-31 — MechInterpLab**: mechanistic interpretability (superposition, SAEs, induction heads, causal tracing, attribution graphs, logit lens).
