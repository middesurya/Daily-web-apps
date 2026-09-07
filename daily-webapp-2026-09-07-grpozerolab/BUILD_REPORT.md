# BUILD REPORT — GRPO-Zero Lab (2026-09-07)

## Summary

Built an interactive laboratory that trains a real ~40k-parameter transformer with **Group Relative Policy Optimization** (the DeepSeek-R1 / RLVR recipe) on the Countdown game, entirely client-side with **zero dependencies**. Validated with a numerical gradient check, a hyperparameter sweep, and a headless-Chromium end-to-end test.

## What shipped

- `engine.js` — reverse-mode matrix autograd, 2-layer causal transformer, Adam, Countdown task, GRPO trainer (PPO-clip, group advantage, KL-to-ref). Node + browser.
- `app.js` — live training driver, 4 canvas charts, rollout-group viewer with advantage coloring, interactive try-it, full control panel.
- `index.html` — dark scientific UI + science explainer with the exact objective.
- `README.md`, `SPEC.md`, `LICENSE` (MIT), `vercel.json`.

## Results (Node, d=32, 2 layers)

- **Gradient check:** max relative error ~1e-7 across tok/attn/MLP/head/LN params → autograd correct.
- **Learning (greedy exact-match, fresh random prompts, no memorization):**
  - K=2 (easy): 0% → **~58–60%** in ~100 steps (~0.4 s/step)
  - K=3 (standard): 0% → **~20–25%**
  - K=4 (hard): learns but low, as expected for the model size.
- **In-browser:** ~340 ms/step; 57% accuracy reached within ~30 steps (~11 s). No console/page errors.

## Key engineering lessons

1. **Position-embedding length is a silent NaN factory.** Total sequence length for K numbers is `3K+4` (prompt `K+5` + answer `2K−1`). An undersized `maxlen` reads past the positional table → `NaN` propagates through the whole step with no error thrown. Compute `maxlen` from `K`, never a guessed constant.
2. **KL to a *random* reference fights learning.** Freezing `π_ref` at initialization means the KL penalty pulls the policy back toward noise. A **periodic trust-region refresh** (`π_ref ← π` every ~20 steps) turns KL into a local leash instead of an anchor to randomness.
3. **Clamp every `exp` in the loss.** PPO ratios `exp(logp − logp_old)` and the k3 KL term can overflow to `Inf`/`NaN` under large policy shifts; clamp the exponent to `[−20, 20]`.
4. **Entropy bonus is the anti-collapse knob.** Without it the policy over-optimizes into deterministic overconfidence (reward hacking its own certainty), and greedy accuracy *drops*. ~0.05 keeps healthy exploration.
5. **Constrained decoding** (masking logits to the valid grammar per position) massively accelerates from-scratch RL by removing wasted probability mass — while still leaving the real reasoning (permutation + operator choice) to be learned.
6. **Shaped + verifiable reward** gives a dense gradient that lets pure-RL-from-scratch converge where a sparse exact-match-only reward would stall.
7. **One GRPO step per `setTimeout(…,0)`** keeps the main thread responsive and lets charts/rollouts repaint between updates — no Web Worker needed at this scale.

## Reusable patterns for the daily-webapp series

- A compact **matrix autograd with backward closures** (`reg(out, ()=>{…})`) is enough to build a correct transformer in vanilla JS and is trivially Node-testable — do gradient checks before any UI.
- **Ship the ML core as a Node-importable module first, validate headless, then inline the UI.** Every convergence bug is cheaper to find in Node than in the browser.
- **Playwright against the pre-installed Chromium** (`/opt/pw-browsers/chromium-1194/chrome-linux/chrome`, `--no-sandbox`) is the fastest way to prove a live-training app actually drives the DOM without console errors.

## Verification performed

- `node --check` on both JS files; `new Function(src)` parse guard.
- Node gradient check + 4-config hyperparameter sweep.
- Headless-Chromium: 11 s of live training, difficulty switching (2/3/4 → correct dynamic inputs), try-it, and a clean console.
