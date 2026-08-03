# BUILD REPORT — MoELab (2026-08-03)

## What shipped
A zero-dependency, single-file (`index.html`) interactive lab that trains a **real sparse Mixture-of-Experts** model live in the browser via a hand-written reverse-mode autodiff engine. Five linked lenses over one live model: Routing Map (decision surface + emergent expert-ownership Voronoi), Load Balancing (utilization histogram + entropy timeline + routing-bias bars), Specialization (per-expert receptive fields), Capacity & Drop (token-dropping under fixed expert capacity), and a Science write-up.

## Idea selection
Checked the full `github.com/middesurya` profile (~30 existing "labs": attention variants, SSM/Mamba, KAN, diffusion, optimizers, interpretability, geometry, world models…). **MoE was completely absent** despite being the dominant 2025–2026 frontier architecture (DeepSeek-V3, Llama 4, Qwen3-MoE, Kimi K2, Mixtral). Chosen for maximal novelty-within-collection + trend alignment, while fitting the collection's "train-live, zero-dep" signature.

## Engineering
- **Verify-first:** wrote `engine.js` as a standalone Node module and validated the full training loop *before* building any UI — loss ↓, accuracy ↑ to 97–100%, and the three balancing regimes producing the expected load-entropy ordering (loss-free > aux > none). This caught the math being right early and made the UI build low-risk.
- Manual autodiff for the whole layer: cross-entropy → selected experts → renormalized top-k gate → router weights. Adam optimizer. Loss-free bias updated outside the gradient (sign of per-expert load error).
- Rendering: `ImageData` grid sweeps for the decision / ownership / receptive-field maps (evaluate on a coarse GxG grid, upscale) to keep ~8k forward passes/frame cheap; lightweight canvas line-charts for curves.
- **Browser-verified:** headless Chromium (Playwright) run — 0 console/page errors, trains to 100%, all five tabs render.

## Pitfalls hit & fixed
1. **Stray CSS typos** (`#5f7characteristics`, `#3a5party`) slipped into a hand-written stylesheet — cosmetic but caught by review before commit. Lesson: eyeball hand-authored CSS values, they don't error.
2. **Playwright resolution:** `playwright` lives in `/opt/node22/lib/node_modules` and ESM ignores `NODE_PATH`; had to `require()` it by absolute path from a `.cjs` file, and the chromium binary is at `/opt/pw-browsers/chromium-1194/chrome-linux/chrome` (not the `chromium/` symlink dir).
3. **Structural vs scalar controls:** changing #experts/top-k/hidden must rebuild the model + Adam state; lr/α/capacity can be applied live on `model.cfg`. Wired accordingly so sliders never desync the optimizer.
4. **Proxy blocks `cli.github.com`** — `gh` CLI could not be installed in this environment; shipped into the existing repo/branch instead of minting a new repo.

## Verification summary
- `node engine.js` → acc 97–100% across datasets; loss-free load-entropy 0.93–0.96 (highest); aux raises balance vs none; capacity+collapse drops ~40% tokens with clear accuracy loss.
- Headless Chromium → NO JS ERRORS; step 68, acc 100%, entropy 0.87, active params 216/624 (genuinely sparse).

## Follow-ups (if revisited)
- Add a second stacked MoE layer to show hierarchical routing.
- Expert-choice routing (vs token-choice) as a fourth balancing method.
- A/B overlay comparing two balancing methods on the same seed simultaneously.
