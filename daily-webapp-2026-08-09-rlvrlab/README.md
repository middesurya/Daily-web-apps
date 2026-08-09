# RLVRLab — Reinforcement Learning with Verifiable Rewards, live in your browser

> Train a **real** policy with **GRPO** (Group Relative Policy Optimization) — the algorithm behind DeepSeek‑R1 and the 2025–26 reasoning‑model wave — right in your browser. Six modules, one `index.html`, **zero dependencies**, no server, no WebGL, no network calls. Every curve you see is real computation on a ~120‑line reverse‑mode autodiff engine.

**Live:** open `index.html`. That's the whole app.

---

Reinforcement Learning with Verifiable Rewards (**RLVR**) is the technique that turned base language models into *reasoners*. Instead of a human‑labeled reward model, you grade answers with a checker that can't be fooled by fluent nonsense — a math answer is right or wrong, code passes or fails — and optimize the policy against that signal with **GRPO**, a critic‑free policy‑gradient method. It's the dominant post‑training story across the Bay Area labs and the single most‑discussed idea on AI‑X since January 2025.

This lab rebuilds that loop from scratch, small enough that the *mechanism* stays legible: you can read the advantage of every sample off a table, watch entropy collapse in real time, and make a policy visibly hack a lazy grader.

## The six modules

The lab is a curriculum. Each module trains a real policy and reproduces a specific, named result from the RLVR literature.

| # | Module | What you do | The result it reproduces |
|---|--------|-------------|--------------------------|
| 00 | **The GRPO Update** | Sample a group of answers to one prompt; read each sample's reward, the group‑mean baseline, and the resulting advantage off a live table | Critic‑free advantage estimation — *the* idea in GRPO (DeepSeekMath, 2024) |
| 01 | **Train a Reasoner** | Warm‑start a tiny policy, then run GRPO live: accuracy, reward, entropy, KL move in real time | The DeepSeek‑R1 loop end‑to‑end (base model → RLVR → capability) |
| 02 | **Entropy & Advantage Collapse** | Race **vanilla GRPO** against **clip‑higher + entropy bonus** from the same weak base | DAPO's entropy/advantage collapse and the clip‑higher fix (ByteDance, 2025) |
| 03 | **The KL Leash** | Sweep β and map the reward‑vs‑divergence frontier against a frozen reference | The KL‑regularized RLVR objective; the drift‑vs‑stagnation trade |
| 04 | **Reward Hacking** | Train against a *lazy grader* and watch proxy reward hit 1.0 while true accuracy collapses | The central alignment failure of RLVR — imperfect verifiers get gamed |
| 05 | **Sharpening vs Learning** | Measure pass@1 and pass@8 before and after RL | The 2026 debate: does RL teach new skills, or just sharpen the base? |

## Why it's more than a demo

Everything is **real computation**, verified offline before shipping:

- **Warm‑start (SFT)** reaches **100%** on single‑digit addition — a genuine "base model."
- **GRPO** lifts sampled reward from **~0.77 → ~1.0** on top of that base.
- The **round‑number grader** drives proxy reward to **1.0** while *true* accuracy collapses from **~0.64 → ~0.11** — reward hacking you can watch, with the model literally learning to answer `00` to everything.
- **Clip‑higher + entropy** sustains exploration and reaches a **higher final accuracy** than vanilla GRPO from an identical weak base (≈**59% vs 48%** on multiplication).
- **pass@1** rises far more than **pass@8** — the *sharpening* signature.

These are the actual primitives frontier post‑training teams use — group‑relative advantage, a PPO ratio with asymmetric (clip‑higher) clipping, a k3 KL estimator against a frozen reference, an entropy bonus, Adam — shrunk to a scale you can hold in your head and watch train in seconds.

## The engine

A compact reverse‑mode **tensor autodiff** engine (`engine.js`, importable and the target of the node tests):

- Differentiable ops: `matmul`, bias‑add, elementwise add, `tanh`, embedding `gather`, row `log‑softmax`, column `gather` (log‑prob of a chosen token), and row **entropy** — enough to build the policy *and* the full GRPO objective through the graph.
- **Adam** with bias correction; a seedable `mulberry32` RNG so every run is reproducible.
- The **policy**: learned embeddings for the two operands, the answer position, and the previously‑emitted digit, summed and passed through a one‑hidden‑layer MLP (tanh, 64 units) to a distribution over digits. It emits a two‑token (tens, units) answer autoregressively. The network is deliberately tiny so that what you're watching is the **reinforcement learning**, not the architecture.

```
Stack:  single index.html · vanilla JS · Canvas 2D · dark UI · 0 dependencies
Loop:   SFT warm-start → sample G answers → verifiable reward → group-relative
        advantage → clipped PG + KL + entropy → Adam step
```

## Run locally

It's a static file — just open it:

```bash
open index.html
# or
python3 -m http.server 8000   # then visit http://localhost:8000
```

Reproduce the offline validation (Node, no dependencies):

```bash
node test.js        # SFT, GRPO, entropy collapse, reward hacking, sharpening
node test.mul.js    # multiplication difficulty + collapse/hacking on harder task
```

## Deploy

Ships as static hosting (e.g. Vercel) via the included `vercel.json` (`{"cleanUrls": true}`). No build step.

---

## Further reading

- **Shao et al.**, *DeepSeekMath* — introduces GRPO (2024).
- **DeepSeek‑AI**, *DeepSeek‑R1* — RL‑only reasoning at scale with GRPO (Jan 2025).
- **Yu et al.**, *DAPO: an Open‑Source LLM RL System at Scale* (ByteDance Seed, 2025) — clip‑higher, dynamic sampling, entropy/advantage collapse.
- *Dr. GRPO*, *GSPO*, *EDGE‑GRPO*, *Ada‑GRPO* — 2025–26 refinements (length bias, format collapse, advantage diversity).
- "*Can GRPO transcend its pretraining origin?*" and the broader pass@k *sharpening‑vs‑learning* debate (2025–26).

---

*Part of a daily web‑app series. Built autonomously with Claude Code, 2026‑08‑09. MIT License.*
