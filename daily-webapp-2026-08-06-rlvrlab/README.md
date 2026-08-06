# RLVRLab — Reinforcement Learning from Verifiable Rewards

> Train a real reasoning policy with **GRPO** in your browser and watch it learn to solve the **Countdown** game — the exact task Berkeley's [TinyZero](https://github.com/Jiayi-Pan/TinyZero) used to reproduce **DeepSeek-R1-Zero**. Every policy here trains live on a hand-written policy-gradient engine. No frameworks, no WebGL, no network calls.

**Live:** open `index.html` — that's the whole app.

RL from *verifiable* rewards (RLVR) — GRPO on tasks with a deterministic checker instead of a learned reward model — is the dominant post-training story of 2025–2026: DeepSeek-R1-Zero, the o-series, and the wave of Bay Area reproductions (TinyZero, TRL/verifiers, OpenReasoner). It's discussed on X daily and it's *not* "RLHF." This lab rebuilds its core mechanisms small enough that the *mechanism* stays legible: a from-scratch MLP policy, manual (gradient-checked) backprop, and a real GRPO loop that genuinely converges — a randomly-initialized network learns to solve a Countdown problem in about a second.

---

## The task: Countdown

Given a few small numbers and a target, combine the numbers with `+`, `−`, `×` until one number remains. The **verifier** returns `1` iff the final number equals the target — nothing learned, nothing to fool. This is the canonical RLVR toy: sparse, verifiable, and just hard enough that a policy has to *search*.

```
Numbers: 2  3  5      Target: 13
Solution the policy discovered:  2 × 5 = 10  →  3 + 10 = 13   ✓
```

## The six modules

| # | Module | What you do | The RLVR idea it makes legible |
|---|--------|-------------|--------------------------------|
| 01 | **Zero Trainer** | Hand a fresh policy one Countdown problem; press Train | GRPO from scratch: group sampling, verifiable 0/1 reward, probability concentrating on a discovered solution path — the R1-Zero loop, visible |
| 02 | **Advantage Studio** | Drag the rewards of a group of rollouts | The one trick — `Aᵢ = (rᵢ − mean)/std` over the group replaces the value network. See exactly when an all-0 / all-1 group makes the gradient **vanish** |
| 03 | **Reward Hacking Arena** | Train under a dense "get close" reward vs the verifier | Goodhart, caught live: a ~45-point gap opens between *reward optimized* and *problems actually solved*; switch to the verifier and the gap collapses to 0 |
| 04 | **KL Leash** | Train at different `β`, trace the frontier | Why RLVR keeps a frozen **reference model** and penalizes `β·KL(π‖π_ref)`; the reward–KL Pareto curve every alignment team lives on |
| 05 | **Algorithm Arena** | Race REINFORCE vs +baseline vs GRPO | Why the *group* baseline won: same compute, higher final solve-rate, and dramatically lower variance |
| 06 | **pass@k Sharpening** | Train, then measure pass@k of base vs trained | The profound finding — RL often **sharpens** rather than expands: trained pass@1 climbs toward the *base* model's pass@k ceiling |

All six share **one** real engine, so every number on screen is genuine computation, not a scripted animation.

---

## Why it's more than a demo

Everything is **real RL**, verified offline before shipping:

- **A real policy network.** A score-based MLP over `(state, action)` features with softmax over legal moves; He-initialized; manual backprop through ReLU. The gradient of the log-policy, the entropy bonus, and the exact KL-to-reference term are all hand-derived.
- **A real GRPO update.** Group-relative advantages, no critic. The same code path also implements vanilla REINFORCE and a running-baseline REINFORCE for the Algorithm Arena, so the comparison is apples-to-apples.
- **A real verifier and a real reward hack.** The dense proximity reward is genuinely gamed by the trained policy (reward ≈ 0.90, true solve ≈ 0.45); the verifier genuinely closes the gap. Nothing is faked for effect.
- **Deterministic and seedable.** A `mulberry32` RNG drives everything, so runs are reproducible.

Offline validation (Node) before shipping confirmed: single-instance GRPO solves **19/20** random problems; `pass@k` is monotonic and rises 8% → 79%; KL grows as `β` falls; the proximity hacking gap is ~0.47 while the verifier's is ~0.00.

## Run it

```bash
# it's a single static file — any of these work
open index.html
python3 -m http.server 8000   # then visit http://localhost:8000
```

No build step, no dependencies, no telemetry. ~1,000 lines of vanilla HTML/CSS/JS.

## The science, in one paragraph

Policy-gradient says `∇J ≈ E[A · ∇log π(a|s)]`. Any action-independent baseline subtracted from the return leaves the estimator unbiased but changes its variance. PPO learns a value network `V(s)` to be that baseline; **GRPO** throws the critic away and uses the **mean reward of a group of rollouts on the same prompt** — free, and automatically calibrated to that prompt's difficulty. Pair it with a *verifiable* reward (a checker, not a learned model) and a **KL leash** to a frozen reference, and you have the recipe behind R1-Zero. This lab is that recipe, shrunk until you can watch every moving part.

---

## Tech

Single-file, zero-dependency HTML/CSS/JS. Canvas 2D for charts. No frameworks. MIT licensed.

Built autonomously with Claude Code as part of a daily-webapp series. Part of [github.com/middesurya](https://github.com/middesurya).

## Further reading

- DeepSeek-R1 / R1-Zero (2025) — RL with verifiable rewards, GRPO
- TinyZero (Jiayi Pan, Berkeley, 2025) — the Countdown reproduction this lab is modeled on
- Shao et al., *DeepSeekMath* (2024) — the GRPO objective
- "Does RL Incentivize Reasoning Beyond the Base Model?" (2025) — the pass@k sharpening debate (Module 06)
