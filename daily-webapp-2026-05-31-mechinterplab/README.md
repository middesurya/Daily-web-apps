# MechInterpLab — Mechanistic Interpretability Laboratory

> An interactive, zero-dependency laboratory for **mechanistic interpretability** — the science of reverse-engineering neural networks into the *features* and *circuits* that drive their behavior. Every model in this app **trains live in your browser** on a hand-written tensor-autodiff engine. No frameworks, no WebGL, no network calls.

Mechanistic interpretability was named one of *MIT Technology Review*'s **2026 Breakthrough Technologies** and has become the dominant safety-research agenda across the Bay Area labs (Anthropic, Goodfire, EleutherAI, Google DeepMind). This lab rebuilds its core results from scratch, small enough that the *mechanisms* stay legible.

**Live:** open `index.html` — that's the whole app.

---

## The six modules

The lab is a curriculum: each module builds on the last, from the geometry of representation up to causal interventions on a live transformer.

| # | Module | What you do | The result it reproduces |
|---|--------|-------------|--------------------------|
| 01 | **Superposition** | Train a toy autoencoder that squeezes *n* sparse features through a 2-D bottleneck | Features get dedicated directions, share directions, or get dropped — depending on sparsity & importance (Anthropic, *Toy Models of Superposition*) |
| 02 | **Sparse Autoencoders** | Train an SAE to recover monosemantic features from a polysemantic activation space | Overcomplete dictionary learning; the λ ↔ L0 ↔ reconstruction tradeoff; feature-recovery via cosine match |
| 03 | **Induction Heads** | Train a 2-layer attention-only transformer on repeated sequences | The in-context-learning circuit forms (prev-token head → induction head). Ablate either head and it collapses to chance |
| 04 | **Causal Tracing** | Activation-patch the trained transformer, clean vs corrupted | A causal (layer × position) heatmap localizing the computation to the two legs of the induction circuit |
| 05 | **Attribution Graphs** | Train a small classifier, draw its per-input circuit, **click nodes to ablate** | Nodes = active features, edges = direct linear contributions; ablation flips predictions |
| 06 | **Logit Lens & Steering** | Read the residual stream layer-by-layer; add steering vectors | The prediction crystallizing across layers; activation-addition control without retraining |

Modules **04** and **06** reuse the transformer you train in **03**, so the causal-intervention story is end-to-end on one model.

---

## Why it's more than a demo

Everything is **real computation**, verified offline before shipping:

- **Superposition** reproduces the canonical feature-dropping / polygon-packing behavior as a function of sparsity.
- **The SAE** recovers ground-truth features at ~0.84 mean cosine similarity with reconstruction loss < 1e-3.
- **The transformer** reaches **100% induction accuracy** and exhibits the textbook off-diagonal induction stripe in its layer-1 attention.
- **Activation patching** shows a clean causal gap (clean logit ≫ corrupted) and the expected two-hotspot map.

These are the actual primitives interpretability researchers use — shrunk to a scale you can hold in your head and watch train in seconds.

## The engine

A ~120-line reverse-mode **tensor autodiff** engine written for this page:

- **12 differentiable ops**: `matmul`, `add`, `sub`, `addBias`, `scale`, `transpose`, `relu`, causal `softmax`, `gather` (embeddings), broadcast, weighted-MSE, L1, cross-entropy.
- **Adam** optimizer with bias correction.
- A separate hook-aware **inference** forward pass supporting head **ablation**, residual-stream **patching**, and **steering** — the substrate for modules 03/04/06.
- Training is **chunked across animation frames**, so the UI stays responsive while models learn.

```
Stack:  single index.html · vanilla JS · Canvas 2D · dark UI · 0 dependencies
Models: 2-layer 1-head attention-only transformer · toy superposition AE · SAE · MLP
```

## Run locally

It's a static file — just open it:

```bash
# any of:
open index.html
python3 -m http.server 8000   # then visit http://localhost:8000
npx serve .
```

## Deploy

Ships as static hosting (e.g. Vercel) via the included `vercel.json`. No build step.

---

## Further reading

- Elhage et al., *Toy Models of Superposition* (Anthropic, 2022)
- Olsson et al., *In-context Learning and Induction Heads* (Anthropic, 2022)
- Bricken et al., *Towards Monosemanticity: Decomposing Language Models with Dictionary Learning* (Anthropic, 2023)
- Ameisen et al., *Circuit Tracing: Revealing Computational Graphs in Language Models* / Attribution Graphs (Anthropic, 2025)
- *Mechanistic Interpretability* — MIT Technology Review, 10 Breakthrough Technologies 2026

---

*Part of a daily web-app series. Built 2026-05-31. MIT License.*
