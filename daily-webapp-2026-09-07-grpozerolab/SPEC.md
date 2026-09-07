# SPEC — GRPO-Zero Lab

**Date:** 2026-09-07 · **Niche:** reasoning reinforcement learning (RLVR / GRPO)

## Idea selection

Surveyed the existing `daily-webapp-*` catalogue (≈28 interactive ML "labs": attention variants, optimizers, diffusion/flow, interpretability, world models, geometry, alignment, protein LMs, neuromorphic, thermodynamics …). The dominant AI story of 2025–26 — **reasoning RL via verifiable rewards (RLVR), driven by GRPO/GSPO after DeepSeek-R1 & o1** — was *absent* from the catalogue. Latent-CoT and alignment labs exist, but none trains a policy with RL. High trend signal on X / Bay-Area AI, scientifically deep, narrow, and distinct.

### Scoring (Novelty 3× · Feasibility 3× · Wow 2× · Learning 2× · Utility 1×)

| Candidate | N | F | W | L | U | Weighted |
|---|---|---|---|---|---|---|
| **GRPO-Zero (RLVR reasoning)** | 5 | 4 | 5 | 5 | 4 | **63** |
| MoE routing lab | 4 | 4 | 4 | 4 | 3 | 51 |
| Speculative decoding lab | 4 | 4 | 3 | 3 | 4 | 45 |
| Mamba/SSM scan lab | 3 | 4 | 3 | 4 | 3 | 43 |

Winner: **GRPO-Zero Lab**.

## Goal

Let a visitor *train a real reasoning model in the browser* with GRPO and watch RLVR work: reward climbs, entropy falls, and correct arithmetic reasoning emerges — with the group-relative advantage visible per rollout.

## Requirements

- **Real training**, no fakes: from-scratch autograd + transformer + GRPO, resettable.
- **Faithful GRPO**: group-relative (critic-free) advantage; PPO-clip surrogate with μ inner epochs; KL to a (refreshed) reference; Adam.
- **Verifiable task**: Countdown-lite — combine `K` numbers with `+ − ×` (left-to-right) to hit a target; reward = exact (1.0) or shaped closeness.
- **Live UI**: reward / exact-match / KL / entropy charts; rollout group viewer with advantage coloring; interactive "try the policy"; full hyperparameter panel; science explainer.
- **Zero dependencies**, static, deployable on Vercel (`cleanUrls`).

## Non-goals

- Not a production model or a language model over natural text. It is a ~40k-param toy; scope stated honestly in-app and in README.

## Architecture

- `engine.js` — `T` tensor autograd (matmul, matmulNT, addRow, LayerNorm, GELU, causal attention, embedding, all with backward); `Model` (token+pos embed → N blocks → final LN → untied head); `Adam`; Countdown vocab/task; `grpoStep`, `sampleCompletion`, `evalAccuracy`. Runs in Node and browser.
- `app.js` — reads hyperparameters, builds model/ref/opt, runs one GRPO step per event-loop tick, renders canvas charts and the DOM rollout viewer, drives try-it.
- `index.html` — layout, dark scientific theme, explainer cards with the exact objective.

## Validation

- Numerical **gradient check** on all parameter groups (max rel err < 1e-3).
- Headless-Chromium end-to-end: training drives the DOM, accuracy climbs, difficulty switching and try-it work, **no console errors**.
- Hyperparameter sweep to pick defaults (K=2, μ=1, lr 2e-3, entropy 0.05, G=8, batch 8).
