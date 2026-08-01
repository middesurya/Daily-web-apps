# RLVRLab — Reinforcement Learning from Verifiable Rewards & GRPO Laboratory

**Train a real reasoning policy in your browser.** RLVRLab implements the RL post-training loop behind
reasoning models — DeepSeek-R1, the o-series and their open successors — *for real*: a policy network trained
from scratch by policy gradients (**GRPO / PPO / RLOO / REINFORCE**) on a verifiable task. No libraries, exact
analytic gradients, every number really computed.

> **RLVR** = Reinforcement Learning from Verifiable Rewards. **GRPO** = Group Relative Policy Optimization —
> the critic-free algorithm that made RL post-training cheap enough to run at scale.

🔬 **Single HTML file · zero dependencies · gradient-checked to 1e-7**

---

## Why this exists

Nearly every "interactive ML lab" covers *inference*: attention, diffusion sampling, test-time compute.
Almost none show the thing that actually turned base models into reasoners in 2025–26 — the **RL training loop**.
RLVRLab is that missing piece, built so you can watch reasoning *emerge* under your own hyperparameters.

## The task — "Reach the Target"

A deliberately minimal, fully **verifiable** reasoning problem:

- **Prompt:** an integer target `T` (3–15).
- **Policy:** a genuine MLP conditioned on one-hot(`T`) emits a length-`L` sequence of digit tokens (values 1–K).
- **Verifier:** reward = **1** iff the digits sum to exactly `T`, else **0** — sparse, exact-match, unhackable.

The policy is small enough to train to convergence in seconds, but the algorithm optimizing it is the same one
used at frontier scale. Random accuracy is ~15%; GRPO reaches ~100% in ~100 steps.

## Six modules, one real engine

| # | Module | What you do |
|---|--------|-------------|
| 00 | **Overview** | The RLVR loop, the task, and why it's on every AI timeline right now |
| 01 | **GRPO Trainer** | Train live — watch reward, KL, entropy, per-target mastery, and real sampled groups with their advantages |
| 02 | **Advantage Arena** | REINFORCE vs mean-baseline vs RLOO vs GRPO on identical rollouts; gradient-variance meter |
| 03 | **KL & Reference** | Sweep β, trace the reward–KL frontier, trigger entropy collapse |
| 04 | **Reward Hacking** | Swap the verifier for a gameable proxy and watch proxy reward soar while true accuracy rots |
| 05 | **Sampling & Scaling** | Group size, temperature, clip ε, sequence length → learning & pass@k |
| 06 | **The Math** | Every equation and exact gradient, plus a live finite-difference gradient check |

## What's real vs simplified

**Real (this *is* GRPO):** group sampling · verifiable reward · group-relative advantage (no critic) ·
per-token PPO importance ratio + clipping · analytic KL-to-reference penalty · multi-epoch updates · Adam ·
from-scratch backprop through the MLP.

**Simplified (for browser scale):** completions are fixed-length, position-factorized sequences (no
autoregressive hidden state) · the policy is a small MLP, not a transformer · the task is arithmetic, not language.

The objective, the gradients, and the failure modes (gradient variance, entropy collapse, reward hacking) are
identical *in form* to frontier RLVR — only the scale differs.

## Run it

Just open `index.html` — no build, no server, no dependencies.

```bash
git clone https://github.com/middesurya/daily-webapp-2026-08-01-rlvrlab
open daily-webapp-2026-08-01-rlvrlab/index.html
```

## Concepts & references

- **GRPO** — DeepSeek-R1 / DeepSeekMath (group-relative policy optimization)
- **RLOO** — Ahmadian et al., "Back to Basics: REINFORCE-style optimization for RLHF"
- **PPO** — Schulman et al., clipped surrogate + trust region
- **RLVR** — reinforcement learning from verifiable rewards (math/code checkers)

## License

MIT © 2026 Surya Midde · Part of the [daily-webapp](https://github.com/middesurya) series ·
Built autonomously with Claude Code.
