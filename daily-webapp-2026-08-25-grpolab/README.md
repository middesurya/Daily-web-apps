# GRPOLab — Reinforcement Learning with Verifiable Rewards, live in your browser

> Train a **real** neural policy with **GRPO / RLVR** from scratch — no frameworks, no WebGL, no network calls. A hand-written Float64 autodiff engine runs the exact objective used to train frontier reasoning models, small enough that every moving part stays visible. Every gradient is checked against finite differences to ~1e‑10.

**Live:** open `index.html` — that's the whole app. One file, zero dependencies.

The defining shift in AI over the last year wasn't a bigger transformer — it was **reinforcement learning with verifiable rewards** (RLVR): the recipe behind OpenAI's o‑series, DeepSeek‑R1, and Berkeley's sub‑$30 **TinyZero** reproduction of the "aha moment." No labeled reasoning traces, no learnable reward model to fool — just a checker that says *right* or *wrong*, and an algorithm (**GRPO**) that turns that single bit into a gradient. GRPOLab rebuilds that loop from first principles.

---

## The seven modules

The lab is a curriculum. Each module trains a live policy or estimator in your browser — nothing is pre‑recorded.

| # | Module | What you do | The result it shows |
|---|--------|-------------|---------------------|
| 01 | **Score function & baseline** | Train a 5‑arm bandit with and without the group baseline | The GRPO group‑mean baseline gives the *same* expected gradient with **~6–7× lower variance** (measured live) |
| 02 | **Verifiable rewards** | Sample a group, score each with the exact verifier | Where the learning signal comes from — and why an all‑right or all‑wrong group produces *zero* gradient |
| 03 | **GRPO training loop** | Press play and watch a policy learn "sum" from a reward alone | 5% → **100%** greedy accuracy; a clean phase transition with entropy collapse |
| 04 | **The aha moment & pass@k** | Record the emergence curve, then measure test‑time scaling | Competence arrives in a burst; **pass@k** and **maj@k** (self‑consistency) keep buying accuracy at inference time |
| 05 | **Reward hacking** | Swap the verifier for a gameable proxy reward | Goodhart's law, live: proxy reward → 1.0 while **true accuracy collapses to ~5%** |
| 06 | **KL trust region** | Tune the KL coefficient β against a frozen reference | The R1‑zero debate in miniature: leash vs. let‑it‑roam |
| 07 | **Math & verification** | — | The GRPO objective, and the finite‑difference gradient checks, run live |

Modules 03–06 share one `Trainer` and the same tiny verifiable task, so the story is end‑to‑end on one system.

---

## The toy that keeps it legible

Frontier RLVR runs on math‑olympiad problems with billion‑parameter models. To keep the *mechanism* in view, GRPOLab uses a tiny verifiable task:

> **Given a target T, emit digits that sum to T.**

```js
// the entire reward function — this is what "verifiable" means
function reward(target, digits) {
  return digits.reduce((a,b) => a+b, 0) === target ? 1 : 0;   // one honest bit
}
```

The policy is a small 2‑layer `tanh` network that maps a state `(target, position, running‑sum)` — one‑hot — to a distribution over digits, decoded autoregressively. At initialization it has no idea what "sum" means; it discovers the rule purely from the reward. Same objective as the real thing, same failure modes (reward hacking, entropy collapse, dead exploration), a million times smaller.

---

## The GRPO objective

```
For each prompt q, sample a group {o_1..o_G} ~ π_θ(·|q).
Score each with the verifier:  r_i = reward(q, o_i).

group-relative advantage (no value network):
  A_i = (r_i − mean_j r_j) / (std_j r_j + ε)

policy-gradient surrogate (advantage shared across an answer's tokens):
  J(θ) = E_q [ (1/G) Σ_i Σ_t A_i · log π_θ(o_{i,t} | q, o_{i,<t}) ]
         − β · KL[ π_θ ‖ π_ref ]      (trust region)
         + λ · H[ π_θ ]               (entropy bonus)

θ ← θ + lr · ∇_θ J        (Adam)
```

The group mean is the baseline — that's the whole reason GRPO needs no separate value/critic network the way PPO does.

---

## Why it's more than a demo

Everything is **real computation**, verified before shipping:

- **Reverse‑mode autodiff from scratch** (Float64): `matmul`, `addBias`, `tanh`, `logSoftmax`, `gather`, plus `entropy` and `KL` ops with hand‑derived backward passes.
- **Gradient‑checked** against central finite differences (ε=1e‑6). Worst relative error across the full policy loss, the entropy term, and the KL term: **< 1e‑9** (run them yourself in module 07, or `node scratch/test.js`).
- **It actually learns.** The GRPO loop takes the policy from ~5% to 100% greedy accuracy on all 19 targets, driven only by the pass/fail reward.
- **The failure modes are genuine.** Reward hacking, entropy collapse, and the pass@k gap are emergent dynamics of this system, not scripted animations.

```
$ node scratch/test.js
PASS  policy full-loss gradient (worst rel err)   9.45e-11
PASS  entropy gradient (worst rel err)            1.53e-10
PASS  KL gradient (worst rel err)                 9.71e-11
PASS  GRPO advantages sum ~ 0                      0
PASS  equal rewards -> zero advantage              0
PASS  GRPO learns sum-to-target (greedy accuracy)  1.000
```

---

## Run it

Just open `index.html` in any modern browser. No build, no server, no install.

To re‑run the offline checks (Node ≥ 18):

```bash
node scratch/test.js      # gradient checks + end-to-end learning
```

---

## Honest limits

- The policy is an MLP, not a transformer — the RL *objective* is the point, and it is identical to what trains a transformer. Keeping the net tiny keeps the gradient checks exhaustive and training instant.
- Real RLVR on hard problems faces *sparse* rewards; that's why frontier runs use large groups, curricula, and long training. Here the reward is dense enough to learn from at small group sizes.
- "Entropy collapse" and the "aha moment" here are faithful *analogues* of the frontier phenomena, not the same scale.

---

## Further reading

DeepSeekMath / GRPO (Shao et al., 2024) · DeepSeek‑R1 (2025) · TinyZero (Jiayi Pan et al., UC Berkeley, 2025) · "Let's Verify Step by Step" (Lightman et al., OpenAI) · RLHF (Christiano et al.; Ouyang et al.) · Specification gaming (Krakovna et al., DeepMind).

---

Part of the **daily‑webapp** series — one production‑ready, from‑scratch AI research lab per day. MIT licensed. Built with [Claude Code](https://claude.com/claude-code).
