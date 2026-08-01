# SPEC — RLVRLab

**Date:** 2026-08-01 · **Niche:** RL post-training for reasoning models (RLVR / GRPO)

## Idea selection

Scored against the existing `github.com/middesurya` corpus (~50 "XxxLab" interactive scientific ML labs).
Key gap identified: the corpus covers *inference-time* reasoning (ReasonForge: test-time compute, MCTS, ToT)
and alignment surface (AlignLab: RLHF/reward-hacking overview) but has **no lab on the actual RL *training* loop
that produces reasoning models** — GRPO / RLVR. This is the single hottest post-training topic on ML X and in
Bay-Area labs in 2025–26 (DeepSeek-R1 popularized GRPO; verifiable-reward RL is the open recipe).

| Criterion (weight) | Score /5 | Note |
|---|---|---|
| Novelty (3×) | 5 | No RLVR/GRPO training lab exists in the corpus |
| Feasibility (3×) | 4 | Real policy-gradient RL is tractable on a tiny verifiable task |
| Wow factor (2×) | 5 | Watch a real policy learn to reason; gradient-checked |
| Learning value (2×) | 5 | Teaches the exact objective + failure modes of frontier RLVR |
| Utility (1×) | 4 | Genuinely useful intuition pump for practitioners |

## Scope

Single self-contained `index.html`, zero dependencies, from-scratch autodiff.

**Task — "Reach the Target":** prompt = integer `T`; policy (MLP conditioned on one-hot(T)) emits `L` digit
tokens (values 1..K); verifier reward = 1 iff sum == T.

**Engine (shared across all modules):**
- `Policy` — 1-hidden-layer tanh MLP, Adam optimizer, from-scratch forward/backprop.
- `trainStep` — group rollout → verify → advantage → per-token clipped PPO surrogate + analytic KL → Adam.
- Advantage estimators: REINFORCE, mean baseline, RLOO, GRPO (z-score).
- Eval: greedy accuracy by target, pass@k, entropy, KL to reference.

**Modules:** 00 Overview · 01 GRPO Trainer · 02 Advantage Arena · 03 KL & Reference · 04 Reward Hacking ·
05 Sampling & Scaling · 06 The Math (with live finite-difference gradient check).

## Correctness gate

- `node` headless: policy trains 15% → 100% greedy accuracy in ~100 steps.
- Gradient check: analytic vs finite-difference rel. error < 1e-3 (achieved ~1e-7).
- Reward-hacking demo: proxy training → 100% "5"-rate, ~8% true accuracy.
- Playwright browser smoke test: zero JS console/page errors across tabs.
