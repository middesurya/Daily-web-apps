# GRPOLab — Reasoning from Verifiable Rewards

> The reasoning revolution of 2025–26 — **DeepSeek‑R1**, the **o‑series**, and every "thinking" model — runs on one idea: teach a model to reason with **reinforcement learning from verifiable rewards (RLVR)**, using **GRPO** (Group Relative Policy Optimization) — PPO with the critic thrown away. GRPOLab trains a **real policy** with real GRPO on a verifiable task, **live in your browser**. From‑scratch reverse‑mode autodiff, **gradient‑checked**, zero dependencies, zero network calls.

**Live:** open `index.html` — that's the whole app. One file, no build step, no server.

---

## Why this exists

Almost every recent leap in AI reasoning came from the same recipe: don't imitate human answers, **reward correct outcomes and let RL find the reasoning**. The workhorse algorithm is **GRPO** — it drops PPO's value network and instead scores each answer *relative to a group of answers to the same prompt*. That one change is why R1‑style training is cheap enough to run at scale.

Most explainers hand‑wave the algorithm with a diagram. GRPOLab **runs it** — a genuine GRPO training loop over a from‑scratch autodiff engine, small enough that every mechanism stays legible, real enough that the policy actually learns to reason in front of you.

## The task: Path‑to‑Target (a verifiable reasoning MDP)

A tiny, fully‑verifiable environment. Starting from a number on a ring `[0…N]`, the policy emits a short **reasoning trace** of operations — `+1  −1  +3  −3  ×2  ■(stop)` — trying to land exactly on the target. The **verifier** gives an **outcome reward** (1 if the final value hits the target, 0 otherwise) — exactly the RLVR setting. The trace *is* the chain of thought; its length is the "thinking budget."

## The six modules

| # | Module | What you do | The idea it makes real |
|---|--------|-------------|------------------------|
| 01 | **GRPO Trainer** | Press Train; watch a fresh policy climb from ~15% to ~100% success | The full GRPO loop: group rollouts → group‑relative advantage `Aᵢ=(rᵢ−mean)/std` → critic‑free policy‑gradient update, with a live rollout viewer |
| 02 | **The Group Baseline** | Compare four baselines on a real group of rollouts | *Why GRPO deletes the critic* — the group mean is an unbiased, zero‑cost baseline; a learned critic adds bias early in training. Gradient variance measured live |
| 03 | **The KL Leash** | Train at a chosen β and watch policy drift from the frozen reference | The `−β·KL(π‖π_ref)` penalty; the k1/k2/**k3** estimators R1 actually uses (k3 is unbiased *and* non‑negative) |
| 04 | **Reward Hacking** | Train on a **hackable proxy** and watch proxy reward climb while true success stalls | Goodhart's law in RLVR — the policy pads its "reasoning" to game a sloppy grader; flip to the exact verifier and honest reasoning returns |
| 05 | **Algorithm Arena** | Race REINFORCE vs REINFORCE+baseline vs GRPO, same seed & budget | GRPO's per‑prompt baseline gives the **lowest‑jitter**, most reliable curve — with no value network |
| 06 | **Emergence & Test‑Time** | Train and watch trace length and accuracy co‑evolve | The reasoning‑era headline: with only outcome rewards, traces **lengthen** as accuracy rises; **pass@k** vs pass@1 and test‑time scaling |

## Why it's more than a demo

Everything is **real computation**, verified offline before shipping:

- **Hand‑written reverse‑mode autodiff.** A 2‑layer MLP policy `x → W₁·tanh → W₂ → logits`, with explicit forward and backward passes and an Adam optimizer — no TensorFlow, no WebGL, no `fetch`.
- **Gradient‑checked ✓.** On load, Module 01 checks the analytic backprop against finite differences. Typical max relative error is **~1e‑9** (≪ 1e‑4), printed in the UI.
- **Real GRPO.** Group‑relative advantages, exact per‑state KL to a frozen reference (the vocabulary is small enough to enumerate; real LLMs use the sampled **k3** estimator shown in Module 03), per‑token gradient normalization — following *DeepSeekMath* (arXiv:2402.03300) and the objective popularized by *DeepSeek‑R1* (arXiv:2501.12948).
- **It actually learns.** A fresh policy goes from ~15% to ~100% success in a few hundred GRPO steps — seconds of in‑browser training.

## Run it

```bash
# it's a single static file — any of these works:
open index.html
# or
python3 -m http.server 8000   # then visit http://localhost:8000
```

No install, no dependencies, no accounts, no telemetry. The model trains client‑side; nothing leaves your machine.

## References

- Shao et al., **DeepSeekMath: Pushing the Limits of Mathematical Reasoning** — introduces GRPO. arXiv:2402.03300
- DeepSeek‑AI, **DeepSeek‑R1: Incentivizing Reasoning Capability in LLMs via RL** — arXiv:2501.12948
- Schulman et al., **Proximal Policy Optimization** — arXiv:1707.06347
- J. Schulman, *Approximating KL Divergence* — the k1/k2/k3 estimators

## Tech

Single `index.html`. Vanilla JS + Canvas 2D. ~48 KB of script. No frameworks, no fonts fetched, no external calls. `vercel.json` is just `{"cleanUrls": true}`.

---

MIT License · open source · part of the [github.com/middesurya](https://github.com/middesurya) **daily‑webapp** series — a new production‑ready POC built end‑to‑end every day.
