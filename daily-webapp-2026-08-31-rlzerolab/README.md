# RLZeroLab — Reinforcement Learning from Verifiable Rewards

> An interactive, **zero-dependency** laboratory for **RLVR** — the training recipe behind DeepSeek-R1 and the 2026 reasoning-model boom. A real neural policy **trains live in your browser**, from scratch, on a hand-written reverse-mode autodiff engine, taught to reason by nothing but a checker that returns 1 or 0. No frameworks, no WebGL, no network calls.

In late 2024, **DeepSeek-R1-Zero** showed that with *no supervised fine-tuning* — just **Group Relative Policy Optimization (GRPO)** and a verifiable reward — a base model teaches itself to reason, jumping from 15.6% → 77.9% on competition math. By 2026, **RLVR** (Reinforcement Learning from Verifiable Rewards) is the dominant recipe across every Bay-Area lab, and its failure modes — reward hacking, entropy collapse, the KL-leash tradeoff — are the field's central engineering problems. This lab rebuilds that entire story small enough that the *mechanisms* stay legible and you can **watch them happen**.

**Live:** open `index.html` — that's the whole app (single self-contained file, ~90 KB).

---

## The six modules

A curriculum that walks up from "capability emerges from a checker" to a live, gradient-checked derivation of GRPO.

| # | Module | What you do | The result it reproduces |
|---|--------|-------------|--------------------------|
| 01 | **The Aha Moment** | Train a policy on a fixed curriculum of verifiable **Countdown** arithmetic problems with sparse 0/1 reward | Greedy **mastery** climbs from random (~1/54) to 100% while entropy decays — capability emerging from nothing but a verifier (R1-Zero, in miniature) |
| 02 | **Advantage Estimators** | Race REINFORCE / +baseline / PPO / GRPO / Dr.GRPO on one task, then measure gradient-estimate variance | A **baseline is a control variate**: it cuts the total variance of the gradient estimate ~60% with no bias. GRPO's σ-division *rescales* (not reduces) variance |
| 03 | **The KL Leash** | Train at a chosen KL coefficient β, then sweep the reward-vs-drift **Pareto frontier** | The reward ↔ faithfulness tradeoff; the three Schulman KL estimators (k1/k2/k3) and why GRPO uses the unbiased, non-negative **k3** |
| 04 | **Reward Hacking** | Give the policy a self-report channel behind a **buggy verifier** | **Proxy reward rockets up while TRUE accuracy flatlines** — Goodhart's law, live. Flip on the robust verifier and the exploit vanishes |
| 05 | **Entropy Collapse** | Push learning rate up / temperature down to kill exploration | Entropy crashes, the policy commits early and freezes below mastery; rescue it with an entropy bonus, higher temperature, or **clip-higher** |
| 06 | **GRPO, Step by Step** | Sample a group, form the exact GRPO loss, differentiate it two ways | Hand-written **reverse-mode autodiff** agrees with central finite differences to **~1e-9** — proof the engine is real |

Every policy is the *same* architecture and engine; the modules only change the reward, the advantage rule, and the regularizers.

---

## Why it's more than a demo

Everything is **real computation**, verified offline before shipping (`node test.js`):

- **Gradient check** — hand-derived reverse-mode autodiff matches finite differences to a max relative error of **~2e-10**.
- **GRPO learns** — reaches **100% greedy mastery** of a Countdown curriculum from sparse verifiable reward alone.
- **Control variates** — a constant baseline reduces the policy-gradient estimator's total variance on **all** tested seeds.
- **Reward hacking** — a buggy verifier opens a measurable **proxy-vs-true accuracy gap**; the robust verifier closes it.
- **KL leash** — higher β provably lowers the achieved KL drift from the reference model.
- **Deterministic** — every run is seeded (a pure `mulberry32` RNG), so the same knobs give the same curves. A real instrument, not a reel.

## The engine

`engine.js` (~500 lines, no imports) is a small but genuine ML stack:

- **Reverse-mode autodiff** over 2-D `Float64` tensors — `matmul`, biases, `tanh`/`relu`, log-softmax with masking, gather, elementwise ops, `clamp`/`min` with correct subgradients — topologically sorted backward pass.
- **A neural policy** — an autoregressive, factorized categorical policy (a shared MLP applied per decision) that builds an arithmetic expression token by token.
- **A verifiable environment** — Countdown-lite: reach a target from three numbers with `+ − ×`; reward is 1 iff the built expression equals the target. Solvability is guaranteed by construction; difficulty scales with the number range and curriculum size.
- **The RLVR algorithm zoo** — REINFORCE, REINFORCE+baseline, PPO (clipped surrogate + learned value critic + inner epochs), GRPO (group-relative, critic-free), Dr.GRPO (no σ / length bias) — with KL-to-reference (k3), an entropy bonus, clip-higher, and Adam with global grad-norm clipping.

## Run it

```bash
open index.html          # the whole app — no build, no server

node test.js             # offline numerical test suite (gradient check, convergence, variance, hacking, KL)
node smoke.js            # headless-browser UI smoke test (needs: npm i playwright)
```

`index.html` is generated by inlining `engine.js` + `ui.js` into `index.template.html`. To rebuild after editing a source file:

```bash
node -e "const fs=require('fs');let t=fs.readFileSync('index.template.html','utf8');t=t.replace('/*__ENGINE__*/',()=>fs.readFileSync('engine.js','utf8')).replace('/*__UI__*/',()=>fs.readFileSync('ui.js','utf8'));fs.writeFileSync('index.html',t)"
```

## A note on scale

This is a **laboratory**, not a language model. The "policy" reasons over a 54-way arithmetic space, not natural language, and "mastery" means solving a small curriculum — the point is that the *learning dynamics* (group-relative advantage, KL drift, reward hacking, entropy collapse) are the **same phenomena** the frontier labs fight at billions of parameters, shrunk until you can watch them in real time and read every line that produces them.

---

Part of a daily-webapp series building zero-dependency, in-browser reproductions of frontier ML. MIT-licensed · open source.
