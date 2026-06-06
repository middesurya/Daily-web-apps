# MuonLab — The Modern Neural-Net Optimizer Laboratory

> An interactive, zero-dependency laboratory for the optimizers that train today's frontier models — built around **Muon**, the matrix-orthogonalizing optimizer that set NanoGPT speedrun records and powered Moonshot AI's trillion-parameter **Kimi K2**. Every optimizer, every Newton–Schulz step, every gradient is **computed live in your browser**. No frameworks, no WebGL, no network calls.

In 2025–2026, optimizer research went from a settled question ("just use AdamW") to one of the most active frontiers in deep learning. Muon — *MomentUm Orthogonalized by Newton-Schulz* (Keller Jordan et al.) — delivers roughly **2× AdamW's token-efficiency** by orthogonalizing each weight matrix's update so every direction gets equal trust. When Moonshot AI scaled it to a **1-trillion-parameter** model, attention logits exploded; their **QK-Clip** fix produced a *zero-loss-spike* run over 15.5T tokens. MuonLab rebuilds these results from scratch, small enough that the *mechanisms* stay legible.

**Live:** open `index.html` — that's the whole app.

---

## The six modules

A curriculum that climbs from the behaviour of classical optimizers up to the matrix-orthogonalizing methods training frontier LLMs.

| # | Module | What you do | The idea it makes concrete |
|---|--------|-------------|----------------------------|
| 01 | **Optimizer Race** | Drop SGD, Momentum, Nesterov, AdaGrad, RMSprop, Adam, Lion onto Rosenbrock / Rastrigin / a ravine / Himmelblau and watch them navigate | How momentum powers through valleys and adaptive rates cut through ill-conditioning — the pathologies Muon attacks at the matrix level |
| 02 | **Newton–Schulz** | Run the 5-step iteration on a real matrix and watch its singular-value spectrum collapse onto 1 | Muon's whole secret: orthogonalize a momentum matrix with only matmuls, no SVD. Compare the aggressive **quintic** vs the exactly-convergent **classic** cubic |
| 03 | **Why Spectral?** | Feed one gradient matrix to SGD, Adam and Muon; compare the update spectra | A well-conditioned update has a *flat* singular spectrum — equal progress in every direction. Watch Muon flatten what SGD leaves anisotropic |
| 04 | **Training Arena** | Train a real 2-layer MLP live (hand-written autodiff) on two-moons / spirals / circles / XOR — **Muon vs AdamW, identical init** | The standard hybrid recipe: Muon on the 2-D weight matrices, Adam on biases & the output vector |
| 05 | **MuonClip** | Train a tiny attention head and watch the max attention logit explode — then switch on QK-Clip and watch it stay bounded | The Kimi K2 scaling story, reproduced: τ-clipping rescales Wq/Wk to cap logits and kill loss spikes |
| 06 | **Optimizer Zoo** | Browse the lineage SGD → Momentum → … → Shampoo → Lion → SOAP → Muon → MuonClip / NorMuon | Update rules, the idea each introduced, and why it mattered |

---

## Why it's more than a demo

Everything is **real computation**, verified offline before shipping:

- **Newton–Schulz** is the genuine iteration. The classic cubic `1.5·X − 0.5·X(XᵀX)` drives every singular value to **1.000**; Muon's tuned quintic rockets the smallest σ from 0.08 → 0.72 in *two* steps and parks the spectrum in the ≈[0.7, 1.3] band — exactly the speed-vs-exactness tradeoff Keller Jordan designed.
- **Singular values** are computed with a from-scratch **Jacobi eigensolver** on GᵀG.
- **The MLP** trains with a real reverse-mode backward pass; Muon and AdamW share an identical initialization for a fair head-to-head.
- **The attention head** in Module 05 uses analytic gradients **verified against finite differences to ~1e-12**. With QK-Clip off, the max logit blows past 5,000; with it on (τ=30) it stays near 34 — and reaches *lower* loss.

These are the actual primitives the optimizer-research community is iterating on right now — shrunk to a scale you can hold in your head and watch run in real time.

## The engine

A small linear-algebra core written for this page:

- Dense `matmul`, `transpose`, `scale`, `add`, Frobenius norm.
- **Jacobi eigendecomposition** → singular values → spectral norm.
- **Newton–Schulz orthogonalization** (quintic Muon coefficients + classic cubic), spectral-norm normalized.
- Optimizer objects: **Adam/AdamW** (bias-corrected, decoupled decay) and **Muon** (momentum buffer → Newton–Schulz → √(d_out)-scaled step).
- A hand-written **MLP** and a single-head **self-attention** layer with full backward passes.

```
Stack:  single index.html · vanilla JS · Canvas 2D · dark UI · 0 dependencies
Math:   Jacobi SVD · Newton–Schulz · Adam/AdamW/Muon · MLP & attention autodiff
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

- Jordan et al., *Muon: An Optimizer for Hidden Layers in Neural Networks* (2024)
- Bernstein & Newhouse, *Modular Norm / Old Optimizer, New Norm* — the spectral-norm view of Muon (2024)
- Kimi Team (Moonshot AI), *Kimi K2: Open Agentic Intelligence* — MuonClip & QK-Clip (2025)
- Gupta, Koren & Singer, *Shampoo: Preconditioned Stochastic Tensor Optimization* (2018)
- Vyas et al., *SOAP: Improving and Stabilizing Shampoo using Adam* (2024)
- Chen et al., *Symbolic Discovery of Optimization Algorithms (Lion)* (2023)
- Loshchilov & Hutter, *Decoupled Weight Decay Regularization (AdamW)* (2019)

---

*Part of a daily web-app series. Built 2026-06-06. MIT License.*
