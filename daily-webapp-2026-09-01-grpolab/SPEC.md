# SPEC — GRPOLab

## One-liner
An in-browser laboratory that trains a from-scratch neural policy with **GRPO** and **RLVR**
and reproduces the emergent adaptive-reasoning behavior of DeepSeek-R1-style models.

## Goal
Build intuition for the #1 AI method of 2026 (reinforcement learning for reasoning) by letting
users *train it themselves* and manipulate every knob, rather than reading about it.

## Core task — AdaptiveThink (verifiable reward)
- Hidden difficulty `N ∈ [1, Nmax]` per episode.
- Actions: `THINK`, `ANSWER` (formatted, terminal), `BLURT` (unformatted, terminal).
- Correct iff `#THINK ≥ N` (must think *enough*); step cost trims optimal length to exactly N.
- Reward: `correctW·1[correct] + formatW·1[format (∧ correct in RLVR)] − cost·steps − β·KL`.

## Policy & learning
- 2-layer MLP: `x=[1, steps/Nref, N/Nref] → tanh(8) → softmax(3)/τ`.
- Exact score-function gradient, hand-derived, no autodiff library.
- GRPO advantage: group z-score with reward-scale floor + clip; KL folded into reward vs. a
  frozen reference policy.
- Estimators: REINFORCE, global-baseline, RLOO, GRPO, Dr.GRPO.

## Modules
1. Training Arena — live GRPO; emergence curves; visible/hidden problem toggle.
2. Advantage Microscope — editable group, live advantages, estimator comparison.
3. Algorithm Lab — 5-estimator race; accuracy + scale-invariant gradient noise.
4. Reward Hacking Bay — composable reward; verifiable vs. proxy; live Goodhart.
5. KL & Entropy Lab — temperature × β phase diagram of convergence.
6. Theory & Math — objective, RLVR, estimator zoo, exact gradient.

## Non-goals
- Not a language model. It models the *phenomenon* (adaptive compute from verifiable reward),
  not token generation.

## Tech
- Vanilla JS + HTML + Canvas, zero dependencies, fully client-side.
- Static deploy; `vercel.json = { "cleanUrls": true }`.
- Dark scientific aesthetic; responsive; theme-colored.

## Success criteria
- GRPO reaches ≥90% accuracy with response length tracking N, stably across seeds.
- Reward-hacking demo collapses true accuracy to ~0% while reward stays high.
- All modules run with zero console errors in a real browser.
