# RLVRLab — Reinforcement Learning with Verifiable Rewards

> An interactive, zero-dependency laboratory for **RLVR** — the recipe that defined the 2026 reasoning era. Every policy in this app **trains live in your browser** on a hand-written tensor + policy-gradient engine. No frameworks, no WebGL, no network calls.

**RL with Verifiable Rewards** replaces the learned reward *model* of classic RLHF with a **program that checks the answer** — did the math work out, did the code pass the tests, did the string match. Reward is `1` or `0`, and it can't be gamed the way a soft reward model can. Pair that verifier with **GRPO** — which throws away the value critic entirely and estimates advantage by comparing a *group* of samples to each other — and reasoning-RL became cheap enough to run everywhere. In 2026 the whole field runs on this playbook, and an entire startup category ("RL environments") exists to sell verifiers.

This lab rebuilds the core mechanics from scratch, small enough that the *algorithms* stay legible and every curve is **computed, not scripted**.

**Live:** open `index.html` — that's the whole app.

---

## The six modules

The lab is a curriculum: each module trains a real policy and isolates one idea, from the raw policy-gradient estimator up to emergent reasoning length.

| # | Module | What you do | The result it reproduces |
|---|--------|-------------|--------------------------|
| 01 | **Policy Gradient 101** | Train REINFORCE on a verifiable contextual task, with the baseline on vs off | The score-function estimator, and why a baseline is unbiased yet slashes variance |
| 02 | **GRPO vs PPO vs REINFORCE** | Race three algorithms on the same task, same seed, same budget | GRPO's critic-free, group-relative advantage matching PPO without a value network — the R1-era workhorse |
| 03 | **RL Environments** | Train a GRPO agent on a corridor with **sparse** terminal reward | The exploration wall of sparse verifiable reward, and how reward shaping breaks it |
| 04 | **Reward Hacking & KL** | Hand the policy an **exploitable** verifier, then leash it with a KL penalty | Goodhart's law live — proxy reward → 1.0 while true accuracy craters — and the KL-to-reference fix |
| 05 | **Emergent Reasoning Length** | SFT a recurrent base model into an evidence integrator, then run RLVR | The R1 "aha-moment" signature: response length grows on its own as accuracy climbs |
| 06 | **Environment Designer** | Compose a task + reward + algorithm + hyperparameters, train, and export | The daily reality of tuning an RLVR run |

Module **05** is the headline: it warms up a base model (SFT) and then lets RLVR — with **correctness as the only reward** — discover that thinking longer pays off. The think-cost dial reproduces the speed–accuracy tradeoff at the heart of test-time compute.

---

## Why it's more than a demo

Everything is **real computation**, verified offline before shipping:

- **REINFORCE / GRPO / PPO** all reach **100%** greedy accuracy on the verifiable contextual task; GRPO matches the critic-based PPO with half the parameters.
- **The corridor agent** climbs from ~33% success to **100%**, and its greedy path snaps to the provably **optimal** route (N−1 steps).
- **Reward hacking** is genuine: with an exploitable verifier the proxy reward hits **100%** while true accuracy collapses to **~33%** (chance for the map); adding a KL penalty pulls the two curves back together.
- **The reasoner** is pretrained into a real evidence integrator whose accuracy rises **monotonically with read-count** (~48% → ~90%), and then RLVR grows its average thinking length **~5×** with no length reward at all.

These are the actual primitives behind modern reasoning models — shrunk to a scale you can hold in your head and watch train in seconds.

## The engine

A single `index.html`, no build step, no dependencies. Under the hood:

- **`makeRNG`** — a seeded mulberry32 PRNG, so every run is reproducible per seed.
- **`MLPPolicy`** — a tiny one-hidden-layer tanh MLP with hand-written forward/backward (the softmax-categorical policy for the contextual and gridworld tasks).
- **`RNNReasoner`** — a small recurrent net (evidence integrator + `THINK`/`ANSWER` policy head + answer head) trained by manual **BPTT**.
- **`Adam`** — a from-scratch optimizer over the flat parameter tensors.
- **Policy-gradient core** — the score-function gradient `∇(−Â·log π(a))`, group-relative (GRPO) / mean-baseline (REINFORCE) / critic (PPO) advantages, a clipped surrogate objective, an entropy bonus, and a KL-to-reference penalty.
- **Canvas charts** — dependency-free line and bar rendering with dual y-axes.

The training math was ported verbatim into the app from an offline test harness that confirmed convergence on every task.

## The science

- **RLVR** — reward = a verifier, `verifier(answer) ∈ {0,1}`. Clean, ungameable-by-design reward on tasks with checkable answers (math, code, logic).
- **GRPO** *(Shao et al., DeepSeek)* — `Âᵢ = (Rᵢ − mean(R₁..G)) / (std(R₁..G) + ε)`. Critic-free advantage; the group is its own baseline.
- **PPO** *(Schulman et al.)* — the clipped surrogate `min(r·Â, clip(r,1±ε)·Â)` with a learned value baseline.
- **KL control** — `loss += β·KL(π_θ ‖ π_ref)` leashes the policy to a trusted reference and is the standard defense against reward hacking.
- **Emergent length / the "aha" debate** — RL-elicited longer reasoning is real, but a 2026 line of work argues the growth is driven by the reward's incentive structure rather than a discrete moment of insight. Module 05 lets you probe exactly that with the think-cost dial.

## Run locally

```bash
git clone https://github.com/middesurya/daily-webapp-2026-07-31-rlvrlab
cd daily-webapp-2026-07-31-rlvrlab
python3 -m http.server 8000   # or: npx serve
# open http://localhost:8000
```

Or just double-click `index.html` — it runs entirely offline.

## Tech

Vanilla JS + HTML + Canvas. Zero runtime dependencies. Deployed on Vercel as a static app (`{"cleanUrls": true}`).

---

*Part of a daily series of interactive research labs at [github.com/middesurya](https://github.com/middesurya). Built autonomously with Claude Code. MIT licensed.*
