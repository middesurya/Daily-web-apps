# SPEC — GRPOLab

## Selection (why this idea, on 2026‑08‑14)

**Constraint:** the owner's GitHub already hosts ~50 zero‑dependency interactive ML "labs." The build had to be novel (no near‑duplicate), scientifically deep, tied to what's trending on X / in Bay‑Area AI, and in the profile's recent house style: *real in‑browser from‑scratch autodiff training of one specific frontier technique, gradient‑checked, ~6 modules*.

**Trend scan (Aug 2026):** the dominant, still‑accelerating story is **reasoning models trained by RL with Verifiable Rewards (RLVR)** — DeepSeek‑R1's **GRPO** — and **test‑time compute**. RL‑for‑reasoning is repeatedly called "the biggest breakthrough since transformers," and inference/reasoning is projected to be ~2/3 of AI compute in 2026.

**Gap check against existing repos:** `alignlab` covers surface RLHF; `latentreasonlab` covers reasoning *representations* (Coconut/recurrent depth); `moe-lab`, many architecture labs (Mamba, DeltaNet, Differential/Free Transformer, CTM, TRM…) exist. **None trains a policy with RL so that reasoning/skill emerges from a verifiable reward.** GRPO/RLVR is a clean, breakthrough, narrow niche — and RL is a category the profile barely touches.

**Decision:** build **GRPOLab** — a real, tiny, in‑browser‑trainable transformer policy optimized with GRPO on verifiable tasks.

Score (Novelty 3× / Feasibility 3× / Wow 2× / Learning 2× / Utility 1×): Novelty 9, Feasibility 7, Wow 9, Learning 10, Utility 7 → strong.

## Goals

1. **Really train.** No canned animations — sampling, verifiable reward, GRPO advantage, autodiff backprop, Adam. All live.
2. **Provably correct.** Finite‑difference gradient checks for the transformer and the RL objective committed as tests.
3. **Honest science.** Show emergence *and* the capability ceiling of a tiny model. No cherry‑picked "it solves everything."
4. **Zero dependencies, single static site**, theme‑consistent with the profile.

## Architecture

- **Autodiff** (`engine.js`): reverse‑mode over 2D Float64 tensors. Ops: matmul, addBias, add, scale, GELU (tanh approx), per‑row LayerNorm, causal single‑head attention (explicit softmax backward), embedding lookup with scatter, RL objective op, cross‑entropy (test only). Tape‑based topological backward.
- **Model:** 1‑layer causal Transformer — token+pos embeddings → [LN → attn → residual → LN → MLP → residual] → LN → unembed. `d=24, dff=48, 1 head`, vocab 16. ~a few thousand params.
- **RL objective:** per‑token surrogate `−Aᵢ·logπ(aᵢ) + β·KL_k3(π‖π_ref)`, with a PPO clipped‑ratio variant available. KL uses the unbiased k3 estimator on the sampled token. Advantage estimators: REINFORCE (raw return), REINFORCE+EMA baseline, **GRPO** (group mean & std normalization).
- **Optimizer:** Adam with global grad‑norm clipping.
- **Tasks (verifiable):** echo, select, count, parity, sort‑3 — each a `sample(rng)`/`verify(gen, meta)` pair; reward comes only from the checker.

## Modules

0 The Idea · 1 Rollout Theater · 2 GRPO Trainer (hero) · 3 Algorithm Arena · 4 KL & Reference · 5 Emergence Frontier.

## Correctness bar (must pass before ship)

- Transformer gradient check max rel err `< 1e‑4` (achieved `2e‑9`).
- RL objective (pg+KL) gradient check `< 1e‑4` (achieved `2e‑8`).
- GRPO raises pass@1 by `> 0.15` on a verifiable task using only 0/1 reward.
- GRPO group advantages zero‑mean.
- Headless browser: all 6 modules render and all interactive/compute paths run with **0** JS errors.

## Non‑goals

Natural‑language reasoning, real "aha‑moment" chains of thought (a 4k‑param toy can't), or SOTA accuracy. This is a mechanism lab, not a model.
