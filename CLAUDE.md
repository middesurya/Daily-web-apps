# CLAUDE.md — daily-webapp build notes

Guidance for autonomous daily-webapp builds in this repo. Keep it current: append patterns and pitfalls after each build.

## The collection's DNA (match it)
The `github.com/middesurya` profile is a series of **zero-dependency, single-file interactive science labs** that **train a real model live in the browser** on a hand-written autodiff engine — no frameworks, no WebGL, no network. Each shrinks a frontier ML idea until the *mechanism* is legible. Pick **narrow, breakthrough, scientific** niches; be genuinely novel vs. every existing repo.

## Avoid duplicating (as of 2026-08-03)
Already built: mechanistic interpretability (mechinterp/grok/circuittrace), differential attention, CTM, tiny recursive models, energy-based transformers, flow matching/meanflow, Muon, BitNet quant, latent reasoning, diffusion LM, criticality/CA, hyperbolic NN, emergent comms, world models/JEPA, test-time training, gaussian splatting, tropical geometry, assembly theory, alignment/reward-hacking, protein LMs, memristors, geometric algebra, thermodynamic training, KAN, neural theorem proving, Mamba/SSM, **and Mixture-of-Experts (2026-08-03, moelab)**.

## Build recipe that works
1. **Look at the profile first**, pick a non-duplicative, trending, scientific niche.
2. **Verify the math offline first.** Write the engine as a standalone `engine.js` Node module with a self-test; confirm loss↓/acc↑ and the key phenomenon BEFORE touching UI. This de-risks the whole build.
3. Embed the *same* engine in `index.html`. Keep `engine.js` as a shipped self-test artifact.
4. One live model, multiple tabs/lenses over it (DRY, deep).
5. `vercel.json` = `{"cleanUrls": true}` for static single-file apps.

## Verification gates (do all three)
- `node engine.js` — math self-test passes.
- Parse-check embedded script: extract `<script>` and `new Function(js)` it in node.
- **Headless Chromium render** to catch runtime/DOM errors and eyeball visuals.

## Environment pitfalls (this remote env)
- **Proxy blocks `cli.github.com`** → `gh` CLI can't be apt-installed. GitHub MCP is scoped to `middesurya/Daily-web-apps`. So: build as a dated subfolder in THIS repo and push to the assigned branch, rather than minting a new repo.
- **Playwright:** installed at `/opt/node22/lib/node_modules` (ESM ignores `NODE_PATH` — `require()` it by absolute path from a `.cjs`). Chromium binary: `/opt/pw-browsers/chromium-1194/chrome-linux/chrome`. Do not run `playwright install`.
- Hand-written CSS: eyeball hex values — typos don't throw, they silently degrade.

## Rendering perf pattern
For decision-surface / ownership / receptive-field maps: evaluate the model on a coarse `GxG` grid (~52–96), write to `ImageData`, upscale by block. Keeps thousands of forward passes/frame cheap. Throttle heavy renders; only render the active tab.

## Structural vs scalar controls
Params that change tensor shapes (#experts, widths, layers) require rebuilding the model + optimizer state. Scalars (lr, regularization weights, capacity) can be applied live on `model.cfg`. Wire them separately so sliders never desync the optimizer.
