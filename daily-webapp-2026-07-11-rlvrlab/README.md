# RLVRLab — Reinforcement Learning for Reasoning Models

> An interactive, zero-dependency laboratory for the algorithms that taught language models to **reason**: policy gradients, PPO, and **GRPO**, trained with **verifiable rewards** (RLVR). Every policy in this app is a real softmax network that **trains live in your browser** on an exact, hand-written policy-gradient engine. No frameworks, no WebGL, no network calls.

In 2025–26 the frontier of AI stopped being about scaling pre-training and became about **RL with verifiable rewards** — let a model generate a chain of thought, *check* whether the final answer is correct, and push the policy toward the reasoning that worked. DeepSeek-R1 showed a critic-free variant, **GRPO**, could do it at scale, and the whole Bay Area retooled around RL environments, reward models, and exploration. This lab rebuilds that stack from the score function up, small enough that the *mechanisms* stay legible.

**Live:** open `index.html` — that's the whole app.

---

## The six modules

The lab is a curriculum. Each module trains a live policy and reproduces one load-bearing result, and they build on one another: the score function (01) gets a baseline (02), the baseline gets a trust region (03), the critic gets replaced by a group (04), and then we break it — reward hacking (05) and entropy collapse (06), the two failure modes that dominate real RLVR runs.

| # | Module | What you train | The result it reproduces |
|---|--------|----------------|--------------------------|
| 01 | **Policy Gradient** | A softmax policy on a verifiable-reward bandit via REINFORCE | The score-function estimator learns the correct token; a **baseline** cancels reward offsets and cuts estimator variance by tens of × with zero bias |
| 02 | **Advantage & GAE** | An actor–critic on a multi-step reasoning chain | Credit assignment: returns → value baseline → **GAE(λ)** trading bias for variance along a trajectory |
| 03 | **PPO Clipping** | PPO with the clipped surrogate objective | The clip region bounds the policy step; KL to π_old stays controlled. Turn clipping off → the run collapses |
| 04 | **GRPO** | Group-Relative Policy Optimization — no critic | A **group mean** replaces the value network and matches PPO-with-critic; larger groups → lower-variance advantage |
| 05 | **Reward Hacking** | RLVR against a hackable proxy reward | **Goodhart, live**: proxy reward climbs while true accuracy craters — until a KL-to-reference penalty reins it in |
| 06 | **Entropy & pass@k** | RL that sharpens a multi-solution policy | **Entropy collapse**: pass@1 rises but solution coverage dies; an entropy bonus restores exploration |

Modules **02** and **03** share the same reasoning-chain environment, and **05**/**06** are the same verifiable-reward setup pushed until it breaks — so the "how it works → how it fails" story is end-to-end.

---

## Why it's more than a demo

Everything is **real computation**, verified offline in a headless browser before shipping (see the numbers, reproducible from the sliders' default seeds):

- **REINFORCE** reaches 100% greedy accuracy. With a **reward offset** of `c = 3`, the no-baseline estimator's second moment is **≈ ×59** larger than the baseline-corrected one — the textbook demonstration of why every policy-gradient method subtracts a baseline (the baseline is invariant to constant reward shifts; the raw estimator is not).
- **GAE** cleanly interpolates from one-step TD (λ=0, low variance, biased) to Monte-Carlo (λ=1, unbiased, high variance) along a real trajectory, and the actor–critic solves the chain.
- **PPO** holds the KL to π_old bounded via clipping and reaches ~100% success; disabling the clip with a high learning rate visibly destabilizes the run.
- **GRPO** reaches 100% accuracy using **only a group-mean baseline** — no value network — and tracks a PPO-with-critic learner given the same sample budget on the same task.
- **Reward hacking** reproduces the true-vs-proxy divergence: with hack weight > 1, proxy reward climbs to its ceiling while true accuracy falls to ~0% and P(hack) → ~99%; raising the **KL-to-reference** coefficient pulls true accuracy back to 100%.
- **Entropy collapse** drops solution coverage@k from ~94% to ~53% as policy entropy → 0 (pass@1 stays 100% throughout); an **entropy bonus** restores coverage to ~94% at no cost to pass@1.

These are the actual primitives that reasoning-RL researchers use — shrunk to a scale you can hold in your head and watch train in seconds.

## The engine

A compact, **exact** policy-gradient toolkit written for this page — no autodiff framework needed, because the policies are tabular/linear softmax and the score function is closed form:

```
policy    π(a|s) = softmax(θ_s)
score     ∇_θ log π(a|s) = e_a − π(·|s)          // exact
REINFORCE θ ← θ + α·(R − b)·∇log π
PPO       L = min( r·A , clip(r, 1±ε)·A ),  r = π/π_old
GRPO      A_i = (R_i − mean R) / std R           // no critic
GAE       A_t = Σ (γλ)^l δ_{t+l},  δ_t = r_t + γV_{t+1} − V_t
```

It also includes a seeded RNG (mulberry32) so every run is reproducible, PPO ratio-clipping with a proper KL(π_old‖π) readout, a value critic, group-relative advantages, KL penalties toward a reference policy, and an entropy bonus with the exact `dH/dθ = −p_j(log p_j + H)` gradient.

```
Stack:  single index.html · vanilla JS · Canvas 2D · dark UI · 0 dependencies
Models: tabular/linear softmax policies · value critic · reference policy · GAE
Envs:   verifiable-reward bandits · a multi-step reasoning-chain MDP
```

## Run locally

It's a static file — just open it:

```bash
# any of:
open index.html
python3 -m http.server 8000   # then visit http://localhost:8000
npx serve .
```

## Deploy

Ships as static hosting (e.g. Vercel) via the included `vercel.json`. No build step.

---

## Further reading

- Schulman et al., *Proximal Policy Optimization Algorithms* (2017) — the clipped surrogate (Module 03)
- Schulman et al., *High-Dimensional Continuous Control Using Generalized Advantage Estimation* (2016) — GAE (Module 02)
- Williams, *Simple Statistical Gradient-Following Algorithms* (1992) — REINFORCE & baselines (Module 01)
- DeepSeek-AI, *DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via RL* (2025) — GRPO (Module 04)
- Lambert et al. / the RLVR line of work (2024–25) — reinforcement learning with verifiable rewards (Modules 01, 05)
- Amodei et al., *Concrete Problems in AI Safety* (2016) & the RLHF reward-model-overoptimization literature — reward hacking / Goodhart (Module 05)
- Yu et al., *DAPO* (2025) — clip-higher and entropy control for reasoning RL (Module 06)

---

*Part of a daily web-app series. Built 2026-07-11. MIT License.*
