# ChunkLab — Tokenizer-Free Dynamic Chunking Laboratory

> An interactive, zero-dependency laboratory for **tokenizer-free** language modeling. Train a real **H-Net dynamic chunking** router live in your browser and watch it discover word boundaries from raw bytes — no tokenizer, no BPE vocabulary, no frameworks. Every model here trains on a hand-written reverse-mode **tensor autodiff engine**. No WebGL, no network calls.

![ChunkLab — End-to-End H-Net module](screenshot.png)

Tokenization is the last hand-engineered, non-differentiable stage in the modern LLM pipeline, and 2026 is the year the field started trying to kill it. This lab rebuilds the core results of that movement from scratch, small enough that the *mechanism* stays legible.

- **H-Net** — *Dynamic Chunking for End-to-End Hierarchical Sequence Modeling*, Hwang, Wang & Gu (CMU / Cartesia), [arXiv:2507.07955](https://arxiv.org/abs/2507.07955). Albert Gu's launch thread — *"tokenization is just a special case of chunking… our architecture is tokenizer-free and simply scales better"* — drew hundreds of thousands of views. A byte-level H-Net beats a BPE Transformer when compute-matched.
- **Byte Latent Transformer (BLT)** — *Patches Scale Better Than Tokens* (Meta FAIR + Stanford + UW); "Fast BLT" [arXiv:2605.08044](https://arxiv.org/abs/2605.08044). Groups bytes into patches by next-byte **entropy**.

**Live:** open `index.html` — that's the whole app.

---

## The six modules

The lab is a curriculum: from *why* tokenizers hurt, through two ways to replace them, to a full model that learns its own tokens end-to-end.

| # | Module | What you do | The result it reproduces |
|---|--------|-------------|--------------------------|
| 01 | **The Tokenizer Tax** | Train a real BPE, then probe its failure modes | Byte-count blindness (the "how many r's in strawberry" bug), typo & casing fragility, compression vs vocabulary size |
| 02 | **Entropy Patching** | Train a byte n-gram; cut patches where next-byte entropy spikes | The BLT heuristic: compute spent where text is unpredictable; boundaries at word starts, zero learned parameters |
| 03 | **The Dynamic Chunking Router** | Train H-Net's cosine routing module live | `pₜ = ½(1 − cos(qₜ, kₜ₋₁))` learns to fire at word boundaries — ~100% supervised accuracy, or unsupervised via the ratio loss |
| 04 | **End-to-End H-Net** | Train the full mini H-Net on a next-byte objective | Boundaries **emerge unsupervised** from the pressure to predict bytes through a compressed bottleneck |
| 05 | **Showdown** | Compare BPE vs entropy vs learned chunking | Compression *and* robustness to character noise — the byte-native robustness advantage |
| 06 | **Emergent Hierarchy** | Explore recursive chunking & the compression dial | bytes → chunks → super-chunks; steer the target chunk size and watch bracketing re-form |

Modules 03, 04 and 06 share one router/model, so the story is end-to-end on a single trained object.

---

## Why it's more than a demo

Everything is **real computation**, verified against numeric gradients before shipping:

- **Autodiff** — analytic gradients match finite differences to 1e-5.
- **The router** reaches **100%** word-boundary accuracy under the supervised objective and discovers boundaries with **no labels** under the ratio loss.
- **The end-to-end H-Net** drops from ~3.5 to **~0.7 bits/byte** while its boundaries migrate onto word and morpheme edges — *unsupervised segmentation, learned purely from next-byte prediction.*
- **The ratio loss** `N/(N−1)·((N−1)FG + (1−F)(1−G))` (minimized at `F = G = 1/N`) steers the average chunk size to any target `N` you dial in.

These are the actual primitives from the H-Net paper — the cosine routing module, straight-through boundary selection, and the confidence-weighted EMA smoothing dechunker — shrunk to a scale you can watch train in seconds.

## The engine

A compact reverse-mode **tensor autodiff** engine written for this page:

- Differentiable ops: `matmul`, `add`, `addBias`, `relu`, `tanh`, row-wise `layernorm`, embedding `gather`, `selectRows`, cosine `boundaryProb`, `crossEntropy`, and the recurrent **EMA smoothing upsampler** (backprop through time).
- **Adam** with bias correction.
- Discrete boundaries in the forward pass with gradients routed through the boundary probabilities (straight-through) — exactly how H-Net stays differentiable.
- Training is **chunked across animation frames**, so the UI stays responsive while models learn.

```
Stack:  single index.html · vanilla JS · Canvas 2D · dark UI · 0 dependencies
Models: byte embedding + encoder MLP · cosine routing module · chunk MLP ·
        EMA smoothing dechunk · byte decoder · live BPE · byte n-gram entropy model
```

## Run locally

It's a static file — just open it:

```bash
open index.html
# or
python3 -m http.server 8000   # then visit http://localhost:8000
```

## Deploy

Ships as static hosting (e.g. Vercel) via the included `vercel.json`. No build step.

---

## Further reading

- Hwang, Wang & Gu, *Dynamic Chunking for End-to-End Hierarchical Sequence Modeling* (2025) — arXiv:2507.07955
- Pagnoni et al., *Byte Latent Transformer: Patches Scale Better Than Tokens* (Meta, 2024); *Fast BLT* (2026) — arXiv:2605.08044
- Sennrich, Haddow & Birch, *Neural Machine Translation of Rare Words with Subword Units* (BPE, 2016)

---

*Part of a daily web-app series. Built 2026-07-29. MIT License.*
