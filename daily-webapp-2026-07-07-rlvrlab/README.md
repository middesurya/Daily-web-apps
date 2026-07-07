# RLVRLab — Reinforcement Learning from Verifiable Rewards Laboratory

> An interactive, zero-dependency laboratory for **RLVR** and **GRPO** — the reinforcement-learning recipe behind the reasoning-model boom. Every policy in this app is a real neural network that **trains live in your browser** on a hand-written reverse-mode gradient engine. No frameworks, no WebGL, no network calls.

Reinforcement Learning from Verifiable Rewards is the dominant post-training method of 2025–2026: sample a chain of thought, **verify the final answer with code** (not a fragile reward model), and reinforce the whole trace. It's how DeepSeek-R1, the o-series, and nearly every open reasoning model are trained — and **GRPO** (Group Relative Policy Optimization) has become the de-facto algorithm for it across the Bay Area labs. This lab rebuilds the entire loop from scratch, small enough that the *mechanism* stays legible and fast enough to watch it learn in seconds.

**Live:** open `index.html` — that's the whole app.

---

## The six modules

A curriculum from the score-function estimator up to 2026's live scientific controversy. All six train against **one** verifiable task — *Reach the Target*: emit a short sequence of numbers that **sums to T**, checked by a programmatic verifier.

| # | Module | What you do | The result it reproduces |
|---|--------|-------------|--------------------------|
| 01 | **REINFORCE** | Train a softmax policy on a K-armed bandit; toggle the baseline on/off | The score-function estimator, and how a **baseline** slashes gradient variance without biasing it — the trick that makes RL trainable |
| 02 | **The Verifier** | Explore the reward landscape of the sum-to-target task; flip to a **lazy** (buggy) verifier | Why RLVR uses *code*, not a learned reward model — and how a verifier bug becomes a reward-hacking loophole |
| 03 | **GRPO Engine** | Train a real per-step policy; watch a live **group rollout** with group-relative advantages | Critic-free RL: the group's own mean/std *is* the baseline. Reward climbs; entropy collapses |
| 04 | **PPO vs GRPO** | Race a value-baseline+clipped PPO against critic-free GRPO on the same seed | GRPO is faster and steadier on sparse 0/1 verifiable rewards, with one fewer network to train |
| 05 | **KL & Reward Hacking** | Loose a policy on the lazy verifier; dial the **β·KL** penalty to a reference | Goodhart's law, live: the policy hacks the loophole; a KL tether to the reference suppresses it |
| 06 | **The pass@k Debate** | Snapshot a base policy, train it, and compare **pass@k** coverage curves | 2026's open question: does RLVR *teach* new reasoning, or only *sharpen/elicit* what the base model already had? |

Modules 03–06 all train the **same policy architecture** on the **same environment** from module 02, so the story is end-to-end: one task, four lenses.

---

## Why it's more than a demo

Everything is **real computation**, verified offline before shipping (`node verify.js`) and again end-to-end in a headless browser. Representative runs (N=7 numbers, L=2, hidden=32):

- **GRPO** lifts mean verified reward from **~0.10 → ~0.93** and **pass@1 from 7% → 92%**, while step-0 policy entropy collapses **1.94 → 0.06 nats** — the sharpening effect, live.
- **REINFORCE** with a baseline reaches **~0.77** average reward vs **~0.53** without it, on identical seeds — variance reduction you can watch.
- **GRPO vs PPO** on sparse binary rewards: GRPO converges to **1.00**, the value-baseline PPO to **~0.4–0.5** in the same budget.
- **Reward hacking** on the lazy verifier: with **β = 0** the hack-rate climbs to **~28%**; with **β = 0.2** it drops to **0.0%** and true-task reward returns to **1.00**.
- **Sharpening**: plain RL drives entropy toward zero (pass@1 up, tail coverage stalls); an **entropy bonus** preserves pass@k coverage while still reaching high pass@1 — the pragmatic fix labs use.

These are the actual primitives reasoning-model researchers tune — shrunk to a scale you can hold in your head.

## The engine

A compact reverse-mode gradient + RL stack written for this page (~500 lines of vanilla JS):

- **Policy** — a per-step MLP: `one-hot(T) · one-hot(prev) · position · remaining-budget → tanh(H) → softmax(N)`, sampled autoregressively into a full completion.
- **Gradients** — hand-derived backprop for three objectives on the softmax: policy-gradient `∇logπ(a)`, an **entropy bonus**, and a **KL-to-reference** penalty. **Adam** with bias correction.
- **Trainers** — `REINFORCE` (with EMA baseline), `GRPO` (group-relative advantages, critic-free), and `PPO` (learned value baseline + clipped surrogate, multi-epoch).
- **Verifiers** — an exact `sum == T` checker and a deliberately **lazy** one (also rewards any answer containing T) for the reward-hacking module.
- **Metrics** — the unbiased **pass@k** estimator `1 − C(n−c, k)/C(n, k)`, policy entropy, and KL divergence, computed exactly.

Training is **chunked across animation frames**, so the UI stays responsive while models learn.

```
Stack:  single index.html · vanilla JS · Canvas 2D · dark UI · 0 dependencies
Models: per-step MLP policy · GRPO / PPO / REINFORCE · programmatic verifier
```

## Run locally

It's a static file — just open it:

```bash
open index.html
# or
python3 -m http.server 8000   # then visit http://localhost:8000
```

## Deploy

Ships as static hosting (e.g. Vercel) via the included `vercel.json`. No build step.

---

## Further reading

- Shao et al., *DeepSeekMath: Pushing the Limits of Mathematical Reasoning* — introduces **GRPO** (2024)
- DeepSeek-AI, *DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via RL* (2025)
- Lambert et al., *Tülu 3 / RLVR: Reinforcement Learning with Verifiable Rewards* (2024–25)
- Schulman et al., *Proximal Policy Optimization Algorithms* (2017)
- Williams, *Simple Statistical Gradient-Following Algorithms* (REINFORCE, 1992)
- Yue et al. & others, 2025–26 — the **pass@k / "does RL elicit or teach reasoning?"** debate

---

*Part of a daily web-app series. Built 2026-07-07. MIT License.*
