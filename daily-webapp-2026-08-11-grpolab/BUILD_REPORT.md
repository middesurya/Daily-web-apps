# BUILD REPORT — GRPOLab (2026-08-11)

## Idea selection

Surveyed the existing `middesurya` daily-webapp corpus (81 `daily-webapp-*` repos). It is saturated with in-browser scientific "Labs" covering neural **architectures** and math/physics of ML: transformers (differential, free, diffusion-LM, energy-based, continuous-thought), SSMs (Mamba, DeltaNet), optimizers (Muon), interpretability (mech-interp, circuit tracing, grokking), plus geometry/physics topics. RLHF was touched conceptually once (AlignLab: Goodhart, reward hacking, Constitutional AI).

**Gap identified:** the *training recipe* that actually created the 2025–26 reasoning-model wave — **GRPO + RLVR** (the DeepSeek-R1 recipe, the "aha moment") — was entirely absent. This is the dominant Bay Area / X AI theme of the period and involves genuine **reinforcement learning** (policy gradients), a modality the whole corpus (supervised autodiff only) never touches. High novelty, high trend-fit, high wow, and it forced new engine machinery rather than a re-skin.

Cross-checked against X/Bay-Area trends: RLVR, GRPO, verifiable rewards, and R1-Zero emergence are the through-line of reasoning-model research; confirmed uncovered.

## What was built

Single-page, zero-dependency app: a real **GRPO trainer** for a verifiable arithmetic reasoning task ("Countdown-lite"), plus 6 interactive modules. `engine.js` (~450 lines) is a from-scratch Float64 policy network + GRPO/PPO trainers with hand-derived, gradient-checked backprop. `app.js` drives the UI (canvas charts, live training loops, rollout theater).

## Engineering log — the hard part was making the science *real*

This build was gated on getting an RL agent to actually learn in-browser. Path, with measurements:

1. **Factorized policy `π(op1|x)·π(op2|x)`** — gradient-checked clean (2.5e-8) but capped at ~0.47 accuracy. Supervised fit of the *same* net also capped at ~0.38 → proved it was a **representation** limit, not optimization or reward sparsity (shaping didn't help either).
2. **Rewrote to an autoregressive policy** — `op2` conditioned on `op1` and the realized intermediate `s1`. New gradient check (PG + entropy + KL objective): **3.05e-9**. Supervised ceiling with enough capacity/epochs → **0.968**, confirming the task is fully learnable.
3. **Escaped mode collapse** with an **entropy bonus** (analytic `dH/dz` gradient) — without it the policy prematurely went deterministic and stalled.
4. **Switched to fixed-dataset training** (a pool of distinct problems, as real GRPO does) instead of an infinite stream. This made convergence reliable and the "master the training set" curve satisfying.
5. **Tuned** to `group=12, lr=0.4, entropyW=0.05, β=0.002, N=32, hidden=64`: reliable **0.19 → ~0.88 avg** (min ~0.78) over 7 seeds, ~300 steps, runs in a few seconds.

Every failure mode discovered along the way became a teaching module: group-collapse (Module 2), the emergence/entropy story (Module 3), PPO's biased-critic disadvantage (Module 4), the KL over-optimization frontier (Module 5), and reward-shaping proxy-hacking (Module 6).

## Verification

- `node -e "new Function(fs.readFileSync(...))"` syntax-validated both JS files.
- Headless Chromium (Playwright) smoke test: all 6 tabs mount, every primary action runs — **0 console errors, 0 page errors**.
- Live run confirmed 81–86% accuracy reached in-browser; screenshots reviewed for all modules.

## Lessons (added to CLAUDE.md)

- For in-browser RL demos, **prove convergence in Node first** (gradient-check + a training loop) before writing any UI. Saved hours.
- When a policy underperforms, **run a supervised fit of the same network** to separate *representation* limits from *optimization/exploration* limits. This single test redirected the whole build.
- **Autoregressive conditioning** is mandatory for multi-step decisions; a factorized joint silently caps accuracy.
- **Entropy bonus + fixed dataset** are what make small-scale policy gradient reliably converge and look good.
- Turn every measured failure mode into a module — honest and pedagogically rich beats a single polished-but-shallow demo.

## Files

`index.html` · `engine.js` (model + trainers) · `app.js` (UI) · `vercel.json` (`{"cleanUrls":true}`) · `README.md`
