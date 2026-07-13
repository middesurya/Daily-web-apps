# RLVRLab — Reinforcement Learning from Verifiable Rewards Laboratory

**Overview:** An interactive, dependency-free browser laboratory for *training-time* reinforcement learning on language-model-style policies. It implements a real **GRPO (Group Relative Policy Optimization)** loop — the algorithm behind DeepSeek-R1-style reasoning models — and uses it to dissect the failure modes the 2026 RLVR literature keeps arguing about on X and in the Bay Area AI scene.

Every curve is produced by live backpropagation through a hand-written autodiff, not a scripted animation.

## Why this topic

The profile already hosts ~80 "interactive lab" builds covering ML *theory* (mechanistic interpretability, diffusion LMs, flow matching, Mamba, optimizers, world models, …). The single biggest untouched gap versus what is actually trending — reasoning models, DeepSeek-R1, o-series, the RLVR/GRPO papers — is **training-time RL for LLMs**. RLVRLab fills exactly that niche without duplicating any existing project.

## The six modules

Each module shares one engine: an MLP policy trained with GRPO on a **verifiable multi-step MDP** ("reach the exact target using +1/+2/+3/×2/−1 within 6 steps"), which stands in for a reasoning task with a programmatic checker.

1. **GRPO Core** — the raw algorithm. Sample a group of G completions, verify each (reward ∈ {0,1}), normalize advantages *within the group* (no critic), update. Live reward/entropy curves and the actual advantage histogram used for each step.
2. **Reward Hacking & the Verification Horizon** — a buggy verifier that also pays out for a spurious ×2-spam shortcut. Watch the **proxy** reward hit 1.0 while the **true** solve rate collapses to 0 — Goodhart's law in real time. Toggle between exploitable / leaky / correct verifiers.
3. **Entropy Collapse & pass@k** — the "RL sharpens but doesn't broaden" debate. Track **pass@1 vs pass@k** and policy entropy; drop the entropy bonus to induce collapse onto a single solution mode and watch diversity die.
4. **KL Anchoring & Over-optimization** — pin the policy to a frozen reference with a KL penalty. Sweep β_KL and read the classic **reward-vs-KL frontier** where reward eventually turns over as divergence grows.
5. **Credit Assignment (outcome vs. process)** — a sparse terminal reward must propagate back 6 steps. Compare it against a **potential-based process reward** (provably policy-preserving) on the identical seed and verifier; the dense signal reaches 80% solve ~3× faster. Per-step advantage heatmaps show where credit lands.
6. **Noisy Verifiers** — flip the verifier's 0/1 label with probability *p* (flaky tests, misfiring LLM judges). Watch learning destabilize, then enable a **robust group filter** (drop zero-variance groups, down-weight low-agreement ones) to recover signal.

## Technical stack

- **Policy:** MLP `in(4) → hidden(16, tanh) → logits(5)`, exact softmax policy-gradient, entropy, and analytic KL gradients, all hand-derived.
- **Optimizer:** Adam with bias correction, written from scratch.
- **RL:** faithful GRPO — group-relative (mean/σ) advantages, no value network; optional entropy bonus, KL-to-reference penalty, and potential-based reward shaping.
- **Environment:** deterministic, seeded (`mulberry32`) verifiable arithmetic MDP.
- **Rendering:** Canvas 2D line/bar/histogram/scatter helpers.
- **Dependencies:** none. Pure vanilla JavaScript, single `index.html`, no build step, no network.

## Verification

Driven end-to-end in headless Chromium (Playwright): all six modules train with zero console/page errors, metrics update live, and the intended phenomena reproduce (reward hacking gap → 1.0; process shaping reaches threshold faster across 4/5 seeds; noisy-verifier degradation and mitigation).

## Deployment & usage

Open `index.html` directly, or serve statically (`python -m http.server`). Ships via Vercel with the included `vercel.json` — zero build configuration.

## Academic grounding

Mirrors 2025–26 work on RLVR / GRPO (DeepSeek-R1), the "verification horizon" and reward hacking, entropy collapse & pass@k sharpening, RLHF/RLVR KL over-optimization, process reward models & implicit step rewards (iStar), and reinforcement learning with verifiable-yet-noisy rewards.

*MIT License · Built autonomously with Claude Code · 2026-07-13 · Educational scale.*
