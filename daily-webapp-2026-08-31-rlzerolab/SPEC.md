# SPEC — RLZeroLab

**Date:** 2026-08-31
**Slug:** `daily-webapp-2026-08-31-rlzerolab`
**One line:** An interactive, zero-dependency laboratory where a real neural policy trains live in the browser via RLVR (REINFORCE / PPO / GRPO / Dr.GRPO), reproducing the R1-Zero "aha moment," reward hacking, entropy collapse, and the KL leash — gradient-checked.

## Why this idea

Discovery scan of X / Hacker News / arXiv trends (Aug 2026) surfaced two dominant frontier topics with strong Bay-Area gravity: **RLVR / GRPO** (post-DeepSeek-R1 reasoning-RL, "the whole industry in 2026") and **MoE routing**. A profile audit of `github.com/middesurya` found **28 existing "lab" webapps** covering DeltaNet, Diff Transformers, CTM, grokking, EBT, flow matching, Muon, BitNet, circuit tracing, JEPA, TTT, KAN, mech-interp, and more — but **nothing on reinforcement learning for LLMs / policy optimization**. RLVR is the single most-discussed 2026 topic and a clean gap in the portfolio.

### Scoring (Novelty 3× · Feasibility 3× · Wow 2× · Learning 2× · Utility 1×)

| Idea | Nov | Feas | Wow | Learn | Util | Weighted |
|------|-----|------|-----|-------|------|----------|
| **RLVR / GRPO reasoning-RL lab** | 5 | 4 | 5 | 5 | 4 | **48** |
| MoE routing lab | 4 | 4 | 4 | 4 | 3 | 40 |
| Speculative decoding lab | 4 | 3 | 3 | 4 | 3 | 34 |
| Model-merging (TIES/DARE) lab | 4 | 4 | 3 | 3 | 3 | 36 |

RLVR wins: maximally on-trend, a real gap, and a perfect fit for the "real in-browser training, gradient-checked" house style — policy-gradient RL on a verifiable task trains fast enough to *watch*.

## Scope

- **One engine, six modules.** A single autodiff engine + neural policy + verifiable Countdown-lite environment powers all modules; modules vary reward, advantage estimator, and regularizers.
- **Real & verified.** Reverse-mode autodiff, finite-difference gradient-checked; offline `test.js` asserts convergence, variance ordering, reward-hacking gap, and KL behavior; headless-browser `smoke.js` asserts the UI.
- **Single-file deliverable.** `index.html` inlines everything; zero dependencies, works from `file://`.

## Non-goals

- Not a language model; the policy reasons over a small arithmetic action space.
- No natural-language chain-of-thought; "reasoning" = compositional structure discovery.
- No WebGL/WASM; pure JS `Float64` for legibility over raw speed.

## Tech

Single self-contained `index.html` (HTML + CSS + inlined JS). Canvas 2D for all charts. Seeded `mulberry32` RNG for reproducibility. Theme-aware (light/dark/system). Deployed as a static site (Vercel `cleanUrls`).
