# GRPOLab — Reasoning-from-RL Laboratory

> A zero-dependency laboratory for **Group Relative Policy Optimization (GRPO)** and **RL from Verifiable Rewards (RLVR)** — the training recipe behind reasoning models like DeepSeek-R1, the o-series, and Tülu 3. Every policy in this app **trains live in your browser** on a hand-written reverse-mode autodiff engine. No frameworks, no WebGL, no network calls.

Through 2025–26 the frontier of AI shifted from *pretraining scale* to *RL on verifiable rewards*: teach a model to reason by rewarding it only when its final answer is checkably correct, and let the chain-of-thought emerge. **GRPO** — the critic-free policy-gradient method introduced in DeepSeekMath and made famous by R1 — is the workhorse of that shift, and it's now the dominant conversation in the Bay Area RL crowd on X. This lab rebuilds its core mechanics from scratch, small enough that the *algorithm* stays legible while it actually learns.

**Live:** open `index.html` — that's the whole app.

---

## The six modules

The lab is a curriculum: from the bare GRPO update, through the design decisions that make it work, up to a real sparse-reward reasoning task.

| # | Module | What you do | The idea it teaches |
|---|--------|-------------|---------------------|
| 01 | **GRPO Engine** | Train a policy on a fully-verifiable target-match task; watch the group, advantages, KL, reward curve, and policy heatmap live | The core loop: sample a **group** of G answers, turn their rewards into **group-relative advantages** `A = (r−μ)/σ`, push probability toward above-average answers |
| 02 | **Critic-Free: PPO vs GRPO** | Race GRPO against a full PPO actor-critic on the same task | Why GRPO exists — the **group mean replaces the value network**, halving the trainable params and removing critic-fit bias, at matched final reward |
| 03 | **RLVR & the “Aha” Moment** | Train two verifiable rewards at once — an **accuracy** reward and a **format** reward | RL from Verifiable Rewards: **no reward model, just rule checks**; the cheap format signal is mastered first, correctness follows (the R1 / Tülu-3 recipe) |
| 04 | **Reward Hacking & the KL Leash** | Start from a competent (SFT-quality) policy, then RL against an **imperfect** proxy with a spurious “trap” answer | Reward-model **overoptimization** — proxy reward stays high while true accuracy collapses; the **β·KL penalty to a frozen reference** holds the policy near its competent prior |
| 05 | **Sampling Geometry: τ & G** | Sweep temperature and group size | Exploration knobs — temperature sets rollout **diversity** (τ→0 kills the gradient); group size sets **advantage-estimate SNR**, with noise falling like `1/√G` |
| 06 | **Countdown Arena** | Give GRPO a set of numbers and a target; it must build an arithmetic expression that hits it exactly | A real **sparse, terminal, verifiable** reasoning task — the canonical “R1-Zero from scratch” Countdown game — solved by trial, group comparison, and reinforcement, with **no demonstrations** |

Modules 01–05 run on a clean **target-match** bandit so the mechanics stay transparent; module 06 graduates to a genuine combinatorial reasoning task with credit assignment.

---

## Why it's more than a demo

Everything is **real computation**, verified offline before shipping:

- **The GRPO engine** drives the target-match policy from ~random (17%) to **100% greedy accuracy**, with the policy matrix converging to a clean identity diagonal and entropy collapsing as it commits.
- **PPO vs GRPO** trains an actual value-head critic (MSE to returns) alongside the critic-free learner; both reach the reward ceiling, and the parameter counter shows the critic's real overhead.
- **RLVR** learns two independent verifiable behaviours (answer + format) from two rule-based rewards, reaching **100% on both**.
- **Reward hacking** is faithful to Gao–Schulman–Hilton: from a pre-trained 100%-accurate policy, RL on a flawed proxy (`trap bonus > 1`) drives true accuracy **down** while proxy reward holds — and raising **β** demonstrably preserves accuracy and lowers KL.
- **Countdown** reaches **100% greedy solve** on a single puzzle and learns a real (imperfect, ~60%) generalizing policy across a puzzle bank — an honest RL ceiling, not a scripted answer.

These are the actual primitives RL-for-reasoning researchers use — shrunk to a scale you can hold in your head and watch train in seconds.

## The engine

A compact reverse-mode setup written for this page:

- A **1-hidden-layer MLP** with any number of **softmax policy heads**, plus manual backprop (`∂ log π(a) / ∂z = 1[a] − p`, chained through ReLU).
- A real **GRPO update**: group sampling with temperature, group-relative advantage normalization, exact categorical **KL to a frozen reference**, and an SGD step.
- A separate **value-critic** MLP for the PPO comparison, trained by MSE to group returns.
- All training is **chunked across animation frames**, so the UI stays responsive while policies learn.

```
Stack:   single index.html · vanilla JS · Canvas 2D · dark UI · 0 dependencies
Method:  GRPO / RLVR · group-relative advantage · KL-to-reference · policy gradient
Tasks:   target-match bandit · dual verifiable rewards · imperfect-proxy · Countdown
```

## Run locally

It's a static file — just open it:

```bash
# any of:
open index.html
python3 -m http.server 8000   # then visit http://localhost:8000
```

## Background & references

- Shao et al., **DeepSeekMath: Pushing the Limits of Mathematical Reasoning** (2024) — introduces GRPO.
- DeepSeek-AI, **DeepSeek-R1** (2025) — GRPO + rule-based rewards; the emergent “aha moment.”
- Lambert et al., **Tülu 3** (2024) — RL from Verifiable Rewards (RLVR).
- Gao, Schulman & Hilton, **Scaling Laws for Reward Model Overoptimization** (2023) — the reward–KL frontier.
- **TinyZero** and other open R1 reproductions — the Countdown task as an RL-from-scratch benchmark.

---

*Built autonomously with Claude Code as part of a daily-webapp series. Educational reconstruction; the toy scale is deliberate — the point is to make the mechanism visible, not to set benchmarks.*
