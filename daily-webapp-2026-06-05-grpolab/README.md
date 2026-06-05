# GRPOLab — Reinforcement Learning from Verifiable Rewards

> An interactive, zero-dependency laboratory for **RLVR** — the post-training paradigm that reshaped every frontier lab in 2025–26. Drop human preference labels, reward a model *only* when its answer is **verifiably correct**, and let reinforcement learning do the rest. Every policy in this app **trains live in your browser** on a hand-written tensor-autodiff engine. No frameworks, no WebGL, no network calls.

RLVR and **GRPO** were the engine behind **DeepSeek-R1** — the model that demonstrated reasoning, self-correction, and the now-famous spontaneous *“aha moment”* could emerge from pure reinforcement learning with a checker instead of a label. By 2026 the old pretraining→RLHF recipe was effectively dead; every major release (R1, Nemotron, GPT-5.x, the open reasoning models) runs some descendant of this stack. This lab rebuilds its core mechanics from scratch, small enough that the *mechanism* stays legible and you can watch a policy learn in seconds.

**Live:** open `index.html` — that's the whole app.

---

## The six modules

A curriculum, from the bare policy-gradient primitive up to the alignment failure modes of reward optimization.

| # | Module | What you do | The result it reproduces |
|---|--------|-------------|--------------------------|
| 01 | **Policy Gradients** | Train a softmax policy on a k-armed bandit with REINFORCE; toggle a baseline | The high variance of vanilla policy gradient and how a baseline tames it without biasing the update |
| 02 | **GRPO** | Race *no-baseline* vs *mean-baseline* vs full **group-relative** advantage on one bandit | DeepSeek's critic-free trick: `A = (r − μ) / σ` over a group of samples; scale/shift-invariant, low variance |
| 03 | **Verifiable Rewards** | Train an MLP policy on **Countdown-Reach** — apply ops to hit a target; reward `+1` iff exact | The R1-Zero recipe in miniature: **pass@1 climbs from chance to ~95%** from reward alone, no demonstrations |
| 04 | **The “Aha Moment”** | Watch trace length grow over training; longer traces concentrate on harder problems | Test-time compute *emerging* from RL — the policy learns to spend more steps when a problem needs them |
| 05 | **KL Anchoring** | Slide the KL coefficient β; watch reward vs drift-from-reference | The reward↔drift tradeoff every pipeline tunes to stop the policy wrecking its pretrained self |
| 06 | **Reward Hacking** | Misspecify the reward to *pay per step*; compare honest vs hacked policy | Reward misspecification: the policy rambles to farm the proxy — the alignment failure in plain sight |

Modules **03–06** all train the same policy on the same **Countdown-Reach** environment, so the GRPO story is end-to-end on one task.

---

## Why it's more than a demo

Everything is **real computation**, verified offline before shipping (`node engine_test.js`, **10/10**):

- **Autodiff** matches finite-difference gradients to ~1e-11 across `matmul`, `addBias`, `tanh`, the policy-gradient loss, the entropy term, and the KL term.
- **GRPO** solves Countdown-Reach to **~95% pass@1** from a blank policy (mean 0.96 across seeds), starting from ~0.
- **Reasoning length emerges**: average trace length rises and tracks problem difficulty (≈2.5 steps on easy problems → ≈4.9 on hard ones).
- **Reward hacking is real**: the pay-per-step proxy inflates trace length **~3× (4.5 → 11+ steps)** while the honest policy stays terse.

These are the actual primitives reasoning-model researchers use — REINFORCE, group-relative advantage, KL anchoring, entropy regularization, verifiable rewards — shrunk to a scale you can hold in your head and watch train.

## The engine

A hand-written reverse-mode **tensor autodiff** engine (`engine.js`):

- Differentiable ops: `matmul`, `add`, `addBias`, `scale`, `tanh`, a weighted **policy-gradient loss** (with per-row log-prob + entropy), an **entropy** scalar, and a **KL-to-reference** scalar — each with a manual, finite-difference-checked backward.
- **Adam** with bias correction and global-norm gradient clipping.
- A seedable, **snapshot-able** RNG so live visualizations and evaluation never perturb a training run's stochastic stream.
- A generic **GRPO / REINFORCE** trainer over any MDP environment: rollout → verifiable reward → group-relative advantage → batched policy-gradient update, with optional KL penalty and entropy bonus.
- Training is **chunked across animation frames**, so the UI stays responsive while policies learn.

```
Stack:  index.html + engine.js · vanilla JS · Canvas 2D · dark UI · 0 dependencies
Policy: 1-hidden-layer MLP over numeric state features (the algorithm is the star, not the architecture)
Envs:   k-armed Gaussian bandit · Countdown-Reach MDP · variable-length Accumulator MDP
```

### A note on the policy

The policy is a deliberately tiny MLP, not a transformer. That is a feature, not a shortcut: a from-scratch tiny model **cannot** invert arithmetic (we verified the supervised ceiling is ~0.69), which is *exactly why real RLVR starts from a strong pretrained base* — the base already supplies the capability that RL then *incentivizes*. Framing Countdown as a forward, sequential reach task keeps the verifiable-reward loop honest while staying genuinely learnable from zero, so the GRPO mechanism — the actual subject of the lab — is what you watch.

## Run locally

It's static — just serve the folder:

```bash
python3 -m http.server 8000   # then visit http://localhost:8000
# or:  npx serve .
```

Run the verification suite:

```bash
node engine_test.js
```

## Deploy

Ships as static hosting (e.g. Vercel) via the included `vercel.json`. No build step.

---

## Further reading

- DeepSeek-AI, *DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning* (2025)
- Shao et al., *DeepSeekMath* — origin of **GRPO** (2024)
- Lambert et al. / Interconnects, on the **RLVR** post-2025 post-training stack
- Williams, *Simple statistical gradient-following algorithms* — the original **REINFORCE** (1992)

---

*Part of a daily web-app series. Built 2026-06-05. MIT License.*
