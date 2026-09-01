# CLAUDE.md — build learnings from GRPOLab (2026-09-01)

Reusable patterns and pitfalls for future daily webapps that implement **trainable
ML in the browser** (this profile's recurring genre).

## RL / policy-gradient training in JS

- **Validate the gradient on a trivial bandit before the real task.** A one-state,
  reward=1-for-action-0 bandit that must converge to `P(a0)→1` instantly catches sign
  errors, shape bugs, and NaNs. It caught a `zeroGrad()` bug here where the return object
  literal (`{ W1, b1:…, W2:new Array(A)… }`) silently **overwrote the weight-gradient matrix
  with a flat array**. Prefer shorthand keys (`{ W1, b1, W2, b2 }`) and build each explicitly.
- **Sparse exact-match rewards don't explore.** `correct = (steps === N)` collapses to a
  degenerate short answer. Use `correct = (steps ≥ N)` + a per-step cost: broad learnable basin,
  and the cost trims length back to the exact optimum. Same emergent behavior, actually trains.
- **Shaping proxies create reward hacking — sometimes where you don't want it.** An
  unconditional format bonus + step cost gives an "answer immediately" attractor that collapses
  GRPO. Make shaping bonuses **conditional on correctness** except in a module that is *about*
  reward hacking.
- **GRPO collapses after it converges.** When a whole group succeeds, reward spread is pure
  KL/sampling noise and the z-score normalizes it to full scale, destroying the policy. Fix with
  a **reward-scale std floor** (not a tiny ε) + **advantage clipping (±3)**. This is real GRPO
  practice, not a hack.
- **Compare estimators with a scale-invariant metric.** Raw gradient variance rewards small
  advantages (makes z-scored GRPO look bad). Use **noise ÷ signal** = mean‖gᵢ−ḡ‖² / ‖ḡ‖². It
  recovers the textbook ordering: no-baseline ≫ mean-baseline > GRPO.

## Frontend / delivery (reaffirmed daily-webapp lessons)

- Single self-contained app; **no `fetch()`** — everything inline / computed on-device.
- `node --check` every JS file; run a **Playwright e2e** against a local static server and
  assert **zero page/console errors** (watch for the automatic `/favicon.ico` 404 — add an
  inline SVG data-URI favicon).
- Static deploy: `vercel.json = { "cleanUrls": true }`; keep JS in a separate `grpo.js` loaded
  via `<script src>` (relative path works with cleanUrls).
- Theme-color meta + dark scientific palette matches the portfolio's house style.

## Portfolio dedup

Before building, enumerate existing repos and pick a **genuinely uncovered** niche. As of
2026-09, the ~103 repos covered attention/architectures, world models, diffusion LMs, interp,
geometry/physics-ML, optimizers, quantization, alignment — but **not** RL-for-reasoning
(GRPO/RLVR). That gap + its status as the #1 X/Bay-Area AI trend made it the pick.
