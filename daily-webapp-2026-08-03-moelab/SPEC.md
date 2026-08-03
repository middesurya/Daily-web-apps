# SPEC — MoELab

**Date:** 2026-08-03
**One-liner:** A real sparse Mixture-of-Experts model trained live in the browser, built to make router collapse, load balancing (Switch aux-loss vs DeepSeek-V3 loss-free bias), expert specialization, and capacity dropping *visible and interactive*.

## Why this idea

MoE is the single dominant architectural trend across every 2025–2026 frontier model (DeepSeek-V3, Llama 4, Qwen3-MoE, Kimi K2, Mixtral), yet it was **absent** from all ~30 prior daily-webapp labs (which covered attention variants, SSMs, interpretability, diffusion, optimizers, geometry). This fills a real gap in the collection with a topic that is both maximally trending and non-duplicative, while matching the collection's signature DNA: zero-dependency, hand-written autodiff, a real model that *trains live in the browser*.

## Scoring (Novelty 3× · Feasibility 3× · Wow 2× · Learning 2× · Utility 1×)

- Novelty: 9 — no MoE lab exists in the profile; loss-free balancing is a 2024 result rarely visualized anywhere.
- Feasibility: 9 — a small MoE-MLP on 2-D data trains in seconds with a manual autodiff; validated offline first.
- Wow: 9 — the emergent Voronoi expert-ownership map and live collapse/balance dynamics are striking.
- Learning: 10 — teaches the actual layer, both balancers, capacity, and specialization from first principles.
- Utility: 7 — a genuine teaching/intuition tool for anyone studying sparse models.

## Scope

Single `index.html`, zero dependencies. One live MoE model; five tabs (Routing Map, Load Balancing, Specialization, Capacity, Science). Standalone `engine.js` mirrors the embedded engine for offline verification.

## Model

- One MoE layer: linear router → softmax gate → top-k select (with optional loss-free bias) → renormalized mix of 2-layer-MLP experts → cross-entropy. Optional always-on shared expert. Adam optimizer. All gradients hand-derived.
- Balancers: Switch auxiliary loss; DeepSeek-V3 loss-free per-expert bias. Capacity factor with token dropping.

## Non-goals

Real language tokens, attention, or GPU. The point is legibility, not scale.

## Acceptance criteria

- Trains to >95% on all datasets in-browser; no JS console errors (verified via headless Chromium).
- Loss-free balancing reaches the highest load entropy of the three methods (verified offline).
- Capacity + collapsed routing produces visible token drops and accuracy loss.
