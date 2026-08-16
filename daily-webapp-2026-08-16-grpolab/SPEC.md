# GRPOLab — Reinforcement Learning from Verifiable Rewards

**Tagline:** Train a real reasoning policy with GRPO in your browser. Watch reward
climb, the KL leash hold, and reasoning emerge — from-scratch, gradient-checked.

## Why this (novelty vs. existing 50+ labs)

The author's portfolio covers architectures (Mamba, KAN, DeltaNet, Differential/Free
Transformers, Diffusion LMs, JEPA), optimizers (Muon), quantization (BitNet),
interpretability (CircuitTrace, Grok), and **inference-time** reasoning (ReasonForge:
MCTS/Best-of-N/ToT) and **broad** alignment (AlignLab: RLHF/reward-hacking).

**Missing — and the #1 Bay Area/X AI story of 2025–2026:** the *training-time* RL
algorithm that actually creates reasoning models. **GRPO** (Group Relative Policy
Optimization, DeepSeek-R1, arXiv:2501.12948) under the **RLVR** paradigm
(Reinforcement Learning from Verifiable Rewards). No existing lab trains a policy with
RL. This is the counterpart to ReasonForge (inference) and AlignLab (preference RL):
outcome-reward RL that "incentivizes reasoning" from scratch.

## Core idea (fully real, not a mock)

A tiny policy network is trained with a faithful GRPO objective on a **verifiable**
sequential task — **Countdown-mini**: reach a target integer from 0 using actions
{+1,+2,+3,STOP} within a step budget. Reward is *verifiable* (did we hit the target?),
sparse, and the action sequence is a literal "reasoning trace."

Implements the genuine GRPO objective:
- Group of G rollouts per prompt; **group-relative advantage** Â=(r−mean)/(std+ε) — no critic.
- **PPO-style clipped** surrogate with ratio = exp(logπ − logπ_old).
- **KL penalty** to a frozen reference policy using DeepSeek's k3 estimator.
- Adam optimizer, hand-derived analytic gradients, **finite-difference gradient-checked** live.

## Modules (7 tabs)

0. **Overview** — RLVR/GRPO explained, DeepSeek-R1 "aha", the objective equation.
1. **GRPO Trainer** — live training; reward/accuracy/KL/entropy curves, live rollouts.
2. **Advantage Anatomy** — group-baseline explorer; variance vs. group size G.
3. **Estimator Arena** — REINFORCE vs PPO-with-critic vs GRPO, side-by-side real runs.
4. **KL Leash** — sweep β; watch reward-hacking & entropy collapse when the leash is cut.
5. **Reward Studio** — verifiable + format + length shaping; Goodhart demonstrations.
6. **Objective & Grad-Check** — term-by-term objective explorer + live gradient check.

## Tech
Single `index.html`, zero dependencies, Float64 math, canvas viz. Deploy: Vercel
static (`{"cleanUrls": true}`). License MIT.

## Scoring
Novelty 3×: fills the one obvious gap (RL training) — highest. Feasibility 3×: micro-task
keeps it real & fast in-browser. Wow 2×: watch RL discover reasoning live. Learning 2×:
teaches the exact DeepSeek-R1 objective. Utility 1×: reference implementation of GRPO.
