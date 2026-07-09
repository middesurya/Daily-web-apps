# RLVRLab — Reinforcement Learning from Verifiable Rewards Laboratory

> An interactive, zero-dependency laboratory for **RLVR** — the reinforcement-learning recipe that turns base LLMs into *reasoning* models (o-series, R1, and the whole 2025–26 wave). Every policy here is a real categorical model **trained live in your browser** by *exact* policy-gradient ascent on a *verifiable* task. No frameworks, no autodiff, no WebGL, no network calls.

Reinforcement Learning from Verifiable Rewards became the dominant post-training story of 2026: instead of a fragile learned reward model, you reward the policy **iff a checker says the answer is correct** (the math checks out, the unit test passes, the proof compiles), then optimize with a critic-free policy-gradient method — **GRPO** and its descendants (DAPO, Dr.GRPO, GSPO). It is powerful, and it is famously unstable. This lab rebuilds the loop small enough that every pathology the frontier labs publish papers about stays *legible* — and lets you drive the model into each one.

**Live:** open `index.html` — that's the whole app.

---

## The six modules

A curriculum: from *why a verifier forces RL at all* up to the open *"sharpening vs learning"* debate.

| # | Module | What you do | The result it reproduces |
|---|--------|-------------|--------------------------|
| 01 | **The Verifiable Reward** | Sample chains from an untrained policy; the verifier stamps each ✓/✗ | Reward `1[sum=T]` is a wall, not a slope — **zero gradient** almost everywhere. Why you *need* RL. |
| 02 | **REINFORCE → GRPO** | Train live; switch between REINFORCE, mean-baseline, and GRPO | GRPO's **group-relative advantage** `A=(r−mean)/std` self-normalizes the signal and kills the variance that thrashes REINFORCE — no value network needed. |
| 03 | **Entropy Collapse** | Push learning rate up, watch entropy fall; rescue it with an entropy bonus / KL penalty | The signature RLVR failure: **entropy → ~0** while accuracy is still climbing → premature determinism, exploration dies. |
| 04 | **Clip-Higher (DAPO)** | Train two policies that differ *only* in the upper PPO clip `ε_high` | **DAPO's Clip-Higher**: raising `ε_high` re-opens the door for rare-but-correct tokens, keeping ~2× the distinct solutions alive at the same accuracy. |
| 05 | **Reward Hacking** | Give the verifier a loophole; watch RL find it | **Goodhart with a gradient**: the proxy reward soars while *true* accuracy crashes to zero. Reward shaping restores it. |
| 06 | **Sharpening vs Learning** | Train across a problem set; sweep pass@k for base vs RL | The 2025–26 debate: RL gives a huge **pass@1** jump, but on broad support the pass@k curves **converge**, and on narrow support RL is **bounded by the base's coverage**. |

Modules 02–06 all run the *same* toy environment and the *same* engine, so the story is end-to-end on one system.

---

## The toy task

A policy `π_θ` emits a chain of `L` digit-tokens from `{0…A−1}`. The **verifier** returns reward **1** if the digits sum to a target `T`, else **0** — a Countdown/GSM-style reasoning task shrunk to a ~50-state MDP. State is `(position, running-sum)`; the policy is an **exact tabular softmax**, so the score function

```
∇θ log π(a|s) = onehot(a) − softmax(θ[s])
```

is computed in **closed form** — no automatic differentiation, no finite differences. Every advantage, PPO clip, entropy bonus, and KL term below is the textbook formula differentiated by hand. Metrics — `P(correct)`, policy entropy, solution entropy, pass@k — are computed by a dynamic program that marginalizes over **all** chains, so the curves are *exact*, not noisy Monte-Carlo readouts.

## Why it's more than a demo

Everything is **real computation, verified offline before shipping**:

- **GRPO** drives `P(correct)` from ~0.30 to **0.998**.
- High-learning-rate runs collapse policy entropy toward **~0.03 nats** (premature determinism).
- **Clip-Higher** retains **41 distinct solutions vs 5** under symmetric clipping — at matched accuracy.
- The **leaky proxy** drives TRUE accuracy to **0.000** while the loophole hit-rate reaches **1.000**; reward shaping restores TRUE accuracy to **0.999**.
- **pass@k**: broad base climbs 0.10 → 0.98 needing 64 samples; the RL policy nails **0.998 at pass@1**.

These are the actual mechanisms of reasoning-model training — shrunk to a scale you can hold in your head and watch train in seconds.

## Concepts implemented

RLVR · GRPO group-relative advantage · PPO clipped surrogate · **DAPO Clip-Higher** · entropy regularization · KL-to-reference · reward shaping · reward hacking / Goodhart's law · pass@k coverage & the sharpening-vs-learning debate.

## Run it

It's a single static file. Any of these work:

```bash
# just open it
open index.html
# or serve it
npx serve .
```

No build step, no install, no telemetry. Read the source — it *is* the paper.

---

*Educational reconstruction. The environment is a deliberately tiny sum-to-target task; quantitative behavior mirrors, but does not reproduce, production reasoning-model training. Not affiliated with any lab; the toy is original, the phenomena are real.*
