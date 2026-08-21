# BUILD REPORT — MoELab (2026-08-21)

## What shipped

A single-file, dependency-free **Mixture-of-Experts routing laboratory**. Six
interactive modules run a from-scratch reverse-mode autodiff engine and train
real MoE layers live in the browser.

## Verification (not vibes)

- **Gradient check:** finite differences vs analytic gradients on `Wr`, `W1`,
  `W2`, `b1` → max error ~**1e-11** (`OK` threshold 1e-4).
- **Training:** 4-expert / 4-cluster MoE reaches **100% accuracy** live; router
  weight gradient norm confirmed non-zero after the gating fix (see below).
- **Balancing:** `aux-loss-free` (proportional bias) → **loadCV 0.010, 0 dead
  experts, 100% accuracy** at 900 steps, averaged clean across 12 seeds.
- **Interpretability:** trained router yields block-diagonal token→expert heatmap
  and **normalized MI = 1.000** (perfect specialization).
- **Headless render:** Playwright/Chromium load of all six modules → **zero
  console/page errors**; canvases draw; training loops advance.

## The bug that mattered (and the lesson)

Initial MoE forward **renormalized** the top-k gates so the selected gate summed
to 1. Under top-1 that pins every gate to exactly 1.0 — so the router's softmax
probabilities **cancel out of the forward pass** and the router receives **zero
gradient** (`‖dWr‖ ≈ 1e-12`). Symptom: turning on *any* balancing appeared to
"break" accuracy, because the balancing term was the *only* signal reaching the
router and it dragged routing off the experts' learned partition.

**Fix:** use the raw softmax gate probability of the chosen expert as its
multiplier (the Switch/DeepSeek formulation) — no renormalization. Router
gradient jumped to ~0.16 and everything trained correctly.

> **Lesson for CLAUDE.md:** In top-k MoE, the *unnormalized* gate value must
> multiply the expert output, or the router gets no learning signal. Never
> renormalize top-1 gates to 1.

## Second lesson: honest dynamics beat a flashy claim

An early version "revived dead experts" dramatically with NE=6 experts / 3
clusters. That drama was an *artifact of the gating bug* — the router stayed at
its random init, so the bias nudge could freely steer it. Once routing trained
properly, redundant experts (NE > K) stayed dead under **every** balancing
method, because the task genuinely has no use for them. Rebuilt Module 3 around
the honest, reliable case (NE = K, balanced clusters) where balancing *prevents*
collapse and drives loadCV to ~0 with no accuracy cost. Copy rewritten to match
reality.

## Third lesson: converge the demo, keep the principle

DeepSeek's `sign(·)` bias update is robust but slow; over a few hundred in-browser
steps it left a residual dead expert. Switched to a **proportional** gradient-free
update `u·(load̄−load_e)/load̄` — same aux-loss-free principle, converges to
loadCV ≈ 0 well within the demo's step budget. Documented the variant in the UI.

## Tuning notes

- Aux-loss weight α default 0.02: visible accuracy tax without total collapse.
- Bias rate u default 0.50: loadCV → 0 by ~400 steps.
- Dense-compute all experts (small NE) keeps routing fully differentiable and
  avoids sparse-index autograd — fine at toy scale.

## Time / process

Discover → dedupe against 30+ existing Labs → verify engine offline (node
gradient checks + multi-seed training) **before** building UI → build 6 modules →
headless-render verify → tune from measured multi-seed data, not guesses.

## What I'd add next

- A real 1-layer attention block in front of the MoE so tokens are contextual.
- Shared-expert toggle (DeepSeekMoE) and fine-grained expert splitting.
- Sinkhorn / soft routing as a fourth balancing regime.
