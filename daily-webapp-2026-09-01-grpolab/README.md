# GRPOLab — Reinforcement Learning for Reasoning, in your browser

> **Daily Webapp · 2026-09-01.** The algorithm behind the 2026 reasoning-model wave —
> **Group Relative Policy Optimization (GRPO)** trained with **Reinforcement Learning
> from Verifiable Rewards (RLVR)** — implemented from scratch and trained *live* on-device.
> No frameworks, no server, no pre-recorded curves. Every plot you see is produced by real
> policy-gradient ascent running in the page.

GRPO + RLVR is the recipe that took DeepSeek-R1-Zero from 15.6% to 77.9% on AIME with **no
supervised fine-tuning** — reasoning emerged from a single bit of verifiable feedback. It was
the single most-discussed method across AI-X and the Bay Area labs through 2025–26. GRPOLab
shrinks that idea until it fits in one browser tab and one glance.

## What it is

A tiny neural policy (a from-scratch 2-layer MLP with **exact, hand-derived score-function
gradients** — no autodiff library) is trained with GRPO on a minimal verifiable-reward task,
**AdaptiveThink**:

> Each episode has a hidden difficulty *N*. The policy repeatedly chooses to **THINK** once
> more or to **ANSWER**. An answer is correct only if it thought *enough* (≥ N steps). The
> only training signal is a verifiable reward (right/wrong) minus a small per-step compute
> cost. Nobody tells it to reason longer — under GRPO it *learns to*, and its response length
> converges to match difficulty.

That reproduces, in miniature, DeepSeek-R1-Zero's iconic result: **accuracy and reasoning
length rise together, and the model allocates test-time compute to match how hard the problem
is.**

## The six modules

| # | Module | What you learn |
|---|--------|----------------|
| 01 | **Training Arena** | Train GRPO live. Watch the R1-Zero emergence curve; length tracks difficulty *N* (1.1, 2.1, 3.1, 4.1, 5.1 THINKs for N=1…5). Hide the problem from the policy and watch adaptive compute break. |
| 02 | **Advantage Microscope** | Why GRPO needs **no value network**. Drag rewards in a live group and see group-relative advantages re-rank samples. Compare GRPO / Dr.GRPO / RLOO / REINFORCE baselining. |
| 03 | **Algorithm Lab** | A controlled bake-off of five critic-free estimators on identical seeds. Scale-invariant **noise ÷ signal** shows baselines roughly halve gradient variance (REINFORCE ≈ 115 → mean-baselines ≈ 62 → GRPO ≈ 55). |
| 04 | **Reward Hacking Bay** | Why the reward must be **verifiable**. Turn off correctness and leave only a hackable format proxy — the policy scores full reward while being 0% correct. Goodhart's law, live. |
| 05 | **KL & Entropy Lab** | The exploration knife-edge. Sweep temperature × KL-β and map which regimes actually converge vs. collapse onto a confident-but-wrong shortcut. |
| 06 | **Theory & Math** | The GRPO objective, RLVR, the estimator zoo, and the exact policy gradient that actually runs — written down. |

## The math that runs

Policy over state **x** = [1, steps/N_max, N/N_max]:

```
h = tanh(W₁x + b₁),   π = softmax((W₂h + b₂)/τ)
```

GRPO advantage for a group of G rollouts on one prompt:

```
Aᵢ = (Rᵢ − mean(R)) / (std(R) + floor)          # clipped to ±3 for stability
Rᵢ = 1[correct] + λ·1[format ∧ correct] − c·steps − β·KLᵢ    # RLVR, KL folded into reward
```

Update (on-policy, ρ ≡ 1 limit of the clipped surrogate → exact score-function estimator):

```
g = Σᵢ Aᵢ · ∇ log πθ(oᵢ);   θ ← θ + lr · g / (B·G)
```

### An honest engineering note

Naïve GRPO here **collapses after converging**: once a whole group succeeds, the reward
spread is pure sampling/KL noise, and the z-score normalizes that noise up to full scale,
destroying the policy. GRPOLab uses the standard mitigations — a **reward-scale floor** in the
denominator (not a numerically-tiny ε) and **advantage clipping** — which is exactly the kind
of stabilization real GRPO implementations carry. Module 05 lets you watch the collapse happen
when you dial those safeguards away via temperature and KL.

## Why the task is honest

GRPOLab does **not** pretend to train a language model. It isolates the *phenomenon* that
makes reasoning-RL remarkable: from one bit of verifiable feedback, with no demonstration of
*how* to reason, a policy discovers *how much* to reason. Everything is real gradient ascent —
nothing is scripted or replayed.

## Run locally

It's two static files. Open `index.html`, or:

```bash
python3 -m http.server 8099   # then visit http://localhost:8099
```

## Stack

Pure vanilla JS + HTML + Canvas. Zero dependencies. Deployed as a static site (`vercel.json`
→ `{ "cleanUrls": true }`).

---

Built autonomously as a **Daily Webapp** · MIT licensed · part of
[github.com/middesurya](https://github.com/middesurya)'s series of interactive ML/science labs.
