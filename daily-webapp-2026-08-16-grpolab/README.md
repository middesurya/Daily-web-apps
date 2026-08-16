# GRPOLab — Reinforcement Learning from Verifiable Rewards

> Train a **real** reasoning policy with **GRPO** — the algorithm behind DeepSeek‑R1
> and o1‑style reasoning models — live in your browser. From‑scratch, gradient‑checked,
> zero dependencies.

**[▶ Live demo](https://daily-webapp-2026-08-16-grpolab.vercel.app)** · single `index.html`, no build step, nothing leaves your machine.

![overview](https://img.shields.io/badge/algorithm-GRPO-57d1ff) ![rlvr](https://img.shields.io/badge/paradigm-RLVR-7cff9b) ![deps](https://img.shields.io/badge/dependencies-0-b98cff)

---

## Why this lab

The 2025–2026 breakthrough in AI is that **reasoning is trained, not prompted**:
DeepSeek‑R1 ([arXiv:2501.12948](https://arxiv.org/abs/2501.12948)) showed you can grow
chain‑of‑thought with *pure reinforcement learning* — let the model try, **check the
answer** (a *verifiable* reward), and reinforce what worked. The engine that made it
cheap is **Group Relative Policy Optimization (GRPO)**
([DeepSeekMath, arXiv:2402.03300](https://arxiv.org/abs/2402.03300)).

Classic PPO trains a second network — a **critic** — to estimate the baseline. GRPO
throws it away: for each prompt it samples a **group** of answers and uses the group's
own mean reward as the baseline. That single idea halves memory and removes the
hardest‑to‑tune network in RLHF. It's what nearly every open reasoning model of 2025 is
trained with.

This lab implements that **exact objective** and runs it for real on a task small enough
to watch learn in seconds — nothing here is mocked or pre‑baked.

## What's real

- **Genuine GRPO objective**: group‑relative standardized advantage, PPO‑style clipped
  surrogate `min(ρÂ, clip(ρ,1±ε)Â)`, and a KL penalty to a frozen reference policy using
  DeepSeek's **k3 estimator** `exp(Δ)−Δ−1`.
- **Real training**: an MLP policy optimized by Adam on hand‑derived analytic gradients.
- **Gradient‑checked**: on page load, analytic gradients are compared against numerical
  finite differences — max relative error is ~`1e-7` (machine precision). Re‑run it
  yourself in the *Objective & Grad‑Check* tab.
- **Verifiable reward (RLVR)**: reward comes from a *checker* (did the running sum hit the
  target?), not a learned reward model — exactly the RLVR setup used for math/code.

## The task — Countdown‑mini

A verifiable‑reward MDP. Start at 0; each step pick `+1`, `+2`, `+3`, or `STOP` within a
step budget. Reward is **+1 iff the running sum lands exactly on the target** when you
stop. The action sequence *is* the reasoning trace:

```
T = 7   →   +3, +3, +1, STOP     ✓  (reward 1)
```

Tiny on purpose, so real RL is fast enough to watch and the emergent strategy is legible.
The *algorithm* is faithful; the *scale* is a toy MDP, not an LLM.

## The seven modules

| # | Module | What it teaches |
|---|--------|-----------------|
| 0 | **Overview** | RLVR/GRPO, the DeepSeek‑R1 result, the full objective equation |
| 1 | **GRPO Trainer** | Watch a policy climb from chance to near‑perfect; live curves & rollouts |
| 2 | **Advantage Anatomy** | The group‑relative baseline; variance vs. group size G |
| 3 | **Estimator Arena** | REINFORCE vs. PPO‑with‑critic vs. GRPO, raced side‑by‑side |
| 4 | **KL Leash** | Cut the leash and watch reward hacking / Goodhart in real time |
| 5 | **Reward Studio** | Shape the reward, read the emergent behavior (you get what you reward) |
| 6 | **Objective & Grad‑Check** | Clipped‑surrogate explorer + live finite‑difference gradient check |

## Run locally

```bash
# no build, no deps — just serve the folder
python3 -m http.server 8000
# open http://localhost:8000
```

The engine is also available as a standalone Node module for testing:

```bash
node -e 'const {GRPOTrainer,gradCheck}=require("./src/engine.js");
  console.log(gradCheck(7));                       // { maxRel: ~1e-7 }
  const t=new GRPOTrainer({env:{targets:[5,6,7,8,9]}});
  for(let i=0;i<300;i++)t.trainStep();
  console.log(t.evalGreedy().acc);                 // ~1.0'
```

## References

- DeepSeek‑AI. *DeepSeek‑R1: Incentivizing Reasoning Capability in LLMs via Reinforcement
  Learning.* [arXiv:2501.12948](https://arxiv.org/abs/2501.12948)
- Shao et al. *DeepSeekMath: Pushing the Limits of Mathematical Reasoning* (introduces
  GRPO). [arXiv:2402.03300](https://arxiv.org/abs/2402.03300)
- Schulman et al. *Proximal Policy Optimization Algorithms.* [arXiv:1707.06347](https://arxiv.org/abs/1707.06347)

## License

MIT © 2026 Surya Midde. Part of the [daily‑webapp](https://github.com/middesurya?tab=repositories&q=daily-webapp) series — a new production‑ready POC built from trending ideas every day.
