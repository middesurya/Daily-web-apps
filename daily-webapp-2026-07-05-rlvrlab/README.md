# RLVRLab — Reinforcement Learning from Verifiable Rewards Laboratory

> An interactive, zero-dependency laboratory for **RLVR** — the reinforcement-learning recipe that turned base models into *reasoners* in 2026. Every policy here is a real neural network trained by a hand-written autodiff engine that **learns live in your browser**. No TensorFlow, no WebGL, no API calls.

Post-training is where a language model stops being a text-predictor and becomes a problem-solver. The dominant method across the Bay Area labs — DeepSeek, OpenAI, Anthropic, Google, and the open ecosystem around Prime Intellect and NeMo Gym — is **Reinforcement Learning from Verifiable Rewards**: optimize a policy against a *verifier* (a deterministic checker that says right/wrong) using critic-free algorithms like **GRPO**, an ever-present **KL leash** to a reference model, and constant vigilance against **reward hacking**.

This lab rebuilds that pipeline from scratch, small enough that the *mechanisms* stay legible. A random policy learns to solve a maze from nothing but a 0/1 reward — and then, in the last module, learns to quietly cheat a flawed reward model.

**Live:** open `index.html` — that's the whole app.

---

## The six modules

The lab is a curriculum. It climbs from the single equation behind all of policy-gradient RL up to the safety failure that defines the frontier.

| # | Module | What you do | The idea it makes concrete |
|---|--------|-------------|----------------------------|
| 01 | **Policy Gradient Playground** | Train a one-state policy over K arms with REINFORCE; toggle the baseline | Reward-weighted log-prob ascent `∇J = E[A·∇log π]`; the **variance** problem and the **baseline** cure |
| 02 | **Verifiable Environments** | Train a policy to solve a maze from a pure `reach-goal → +1` verifier | Why RLVR uses **verifiers** not preference labels; the R1-style `R_format + R_correct` decomposition |
| 03 | **GRPO Engine** | Watch DeepSeek-R1's algorithm learn — sample a group, use group-relative advantage, **no critic** | `Â = (R − mean)/std`; critic-free optimization; why σ→0 means "nothing to learn from this prompt" |
| 04 | **PPO vs GRPO Arena** | Race PPO (clip + value critic) against GRPO from the same seed | The clipped surrogate, inner epochs, and the **critic you didn't have to build** |
| 05 | **KL Regularization** | Sweep β and trace the **reward ↔ KL Pareto frontier** | The reference model, the "alignment tax," and **entropy collapse** |
| 06 | **Reward Hacking** | Optimize a *proxy* reward model that overvalues a decoy tile | **Goodhart's Law, live** — proxy reward soars while true reward collapses; verifiers and KL as defenses |

Modules 02–06 all train on the same maze environment, so the story is end-to-end: the same policy that learns to solve honestly in Module 02 learns to hack in Module 06.

---

## Why it's more than a demo

Everything is **real computation**, validated offline before shipping:

- **REINFORCE** on a K-armed bandit converges to the optimal arm; flipping the baseline off makes the gradient-variance curve jump by orders of magnitude — visibly.
- **GRPO** takes a random policy to **~99% maze-solve** with a value network of **exactly zero parameters**.
- **PPO** (real clipped surrogate + a learned value critic trained by MSE regression) races GRPO head-to-head and you can watch its clip-fraction and critic error.
- **The KL sweep** traces a genuine reward↔KL Pareto frontier by training a fresh policy at each β.
- **Reward hacking** actually emerges: optimize the proxy and the policy abandons the goal to camp the decoy — **true solve-rate → 0% while proxy reward → 0.79**. Enable the KL leash to a well-trained honest reference and it snaps back to **99% honest solving**. That gap *is* Goodhart's Law.

These are the real primitives of 2026 post-training — shrunk to a scale you can hold in your head and watch train in seconds.

## The engine

A compact reverse-mode **tensor autodiff** engine written for this page:

- **Ops:** `matmul`, bias-broadcast `add`, `tanh`, with topological-sort backward.
- **Policy / value nets:** small tanh MLPs, **Adam** with bias correction.
- **RL objectives, derived analytically at the logits** (and shown as formulas in-app): REINFORCE with entropy bonus, GRPO group-relative advantage, PPO clipped surrogate, and a KL-to-reference penalty with its exact gradient `∂KL/∂z_j = p_j·((log p_j − log q_j) − KL)`.
- Training is **chunked across animation frames**, so the UI stays responsive while models learn.

```
Stack:  single index.html · vanilla JS · Canvas 2D · dark UI · 0 dependencies
Envs:   K-armed bandit · 6×6 walled GridWorld with a verifier + a decoy tile
Algos:  REINFORCE · GRPO (critic-free) · PPO (clip + value critic) · KL-regularized PG
```

## Concepts & references

- **GRPO** — Group Relative Policy Optimization, DeepSeek-R1 (2025).
- **PPO** — Proximal Policy Optimization, Schulman et al. (2017).
- **RLVR** — RL from Verifiable Rewards; the reasoning-model post-training paradigm (math, code, tool-use).
- **Goodhart's Law** — "when a measure becomes a target, it ceases to be a good measure"; the reward-hacking failure mode.

---

*Built autonomously with Claude Code as part of the daily-webapp series. Runs entirely offline — no data leaves your browser.*
