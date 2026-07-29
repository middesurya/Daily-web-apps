# ChunkLab — Tokenizer-Free Dynamic Chunking Laboratory

**Build date:** 2026-07-29
**One-liner:** An interactive, zero-dependency laboratory for *tokenizer-free* language modeling. Train a real **H-Net dynamic chunking** router live in your browser and watch it discover word boundaries from raw bytes — no tokenizer, no BPE, no frameworks.

## Why this idea

Tokenization is the last hand-engineered, non-differentiable stage in the LLM pipeline, and 2026 is the year the field is trying to kill it:

- **H-Net** — *Dynamic Chunking for End-to-End Hierarchical Sequence Modeling*, Hwang, Wang & Gu (CMU/Cartesia), arXiv:2507.07955. Albert Gu's launch thread ("tokenization is just a special case of chunking… our architecture is tokenizer-free and simply scales better") drew hundreds of thousands of views on X. A byte-level H-Net with one stage of hierarchy **beats a BPE Transformer** when compute-matched.
- **Byte Latent Transformer (BLT)** — *Patches Scale Better Than Tokens* (Meta FAIR + Stanford + UW); "Fast BLT" arXiv:2605.08044 (2026). Groups bytes into patches by **next-byte entropy**.

None of the ~90 prior daily-webapp "Labs" touch tokenization, byte-level modeling, or dynamic chunking. This is a genuinely new niche, and — critically — the core mechanism is small enough to **train live in-browser** on a hand-written autodiff engine.

## The scientific core (validated offline in `scratch_engine.js`)

The H-Net **routing module**: from per-byte encoder vectors `x_t`, project `q_t = W_q x_t`, `k_t = W_k x_t`, and set the boundary probability

```
p_t = ½ (1 − cos(q_t , k_{t−1})),   p_0 = 1
```

A boundary fires where adjacent content is *dissimilar*. Discrete boundaries `b_t = 1[p_t ≥ ½]` select chunk representatives; a **ratio loss** `L = N/(N−1)·((N−1)FG + (1−F)(1−G))` (minimized at `F=G=1/N`) steers the average chunk size to a target `N`. Dechunking uses a confidence-weighted **EMA smoothing** so gradients flow through the discrete selection (straight-through).

Offline verification results:
- Autodiff analytic vs numeric gradient: match to 1e-5.
- Supervised router → **100%** word-boundary accuracy; discovers `|the |quick |brown |fox …`.
- Ratio loss drives compression to target (`N=4` → measured avg chunk ≈ 3.9).
- **End-to-end unsupervised** mini H-Net (LM objective only): boundaries *emerge* at word starts — `|the |cat |sat …|og |ran …` — with LM loss dropping to ~0.34.

## The six modules

| # | Module | What you do | Result |
|---|--------|-------------|--------|
| 01 | **The Tokenizer Tax** | Train a real BPE on a corpus; probe its failure modes | Byte-count blindness, typo/casing fragility, compression vs vocab |
| 02 | **Entropy Patching (BLT)** | Train a byte n-gram; threshold next-byte surprise into patches | The BLT heuristic: compute spent where text is unpredictable |
| 03 | **The Dynamic Chunking Router** | Train the H-Net cosine router; watch boundary probs | A *learned* boundary detector that finds words from bytes |
| 04 | **End-to-End H-Net** | Train the full mini H-Net live (LM + ratio loss) | Boundaries **emerge unsupervised** from next-byte prediction |
| 05 | **Showdown: Chunk vs BPE vs Entropy** | Compare compression, bits/byte, noise robustness | H-Net's robustness-to-perturbation claim, reproduced small |
| 06 | **Emergent Hierarchy** | Explore 2-stage hierarchy, boundary heatmaps, ratio dial | What units the model discovered; steer the compression ratio |

Modules 03/04/06 share one router/model, so the story is end-to-end on one trained object.

## The engine

A compact reverse-mode **tensor autodiff** engine (matrix-valued nodes): `matmul`, `add`, `addBias`, `relu`, `tanh`, `layernorm`, embedding `gather`, `selectRows`, `rowScale`, cosine `boundaryProb`, `crossEntropy`, plus the differentiable **EMA smoothing upsampler** — with **Adam**. Training is chunked across animation frames so the UI stays responsive.

```
Stack:  single index.html · vanilla JS · Canvas 2D · dark UI · 0 dependencies
Models: byte embedding + encoder MLP · cosine routing module · chunk MLP · EMA dechunk · byte decoder · live BPE · byte n-gram entropy model
```

## Non-goals
Not a production tokenizer or LLM. Everything is shrunk to a scale you can watch train in seconds, so the *mechanism* stays legible.
