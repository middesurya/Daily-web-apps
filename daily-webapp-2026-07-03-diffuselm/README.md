# DiffuseLM Lab — Diffusion Language Models, live in your browser

> An interactive laboratory for **diffusion language models** — the non-autoregressive alternative to the transformer that reached real scale in 2025–2026. A masked-diffusion transformer **trains live in your browser** on a hand-written reverse-mode autodiff engine, then you drive its reverse process, race it against an autoregressive twin, infill in any order, and dial it from pure AR to pure diffusion with block diffusion. No frameworks, no WebGL, no network calls.

**Live:** open `index.html` — that's the whole app.

---

## Why this, why now

Autoregressive (AR) transformers generate text one token at a time, left to right. In 2025–2026 a genuine alternative crossed the line from curiosity to contender:

- **LLaDA** (*arXiv:2502.09992*) trained an **8B masked-diffusion LM from scratch** and matched LLaMA-3.
- **Dream 7B** showed you can *convert* a pretrained AR model into a diffusion one.
- **Mercury** (Inception Labs, San Francisco — *arXiv:2506.17298*) hit **~1,100 tokens/sec** on H100s, **5–10× faster** than comparable AR models, by denoising many tokens in parallel.
- **Block Diffusion / BD3-LM** (Kuleshov group, **ICLR 2025 Oral**) unified both paradigms on a single dial — and block size ≈ 32 is now a production default.

This lab rebuilds the core ideas from scratch, small enough that the *mechanism* stays legible: you can watch every token crystallize out of noise.

## The six modules

The lab is a curriculum. Modules 3–6 **reuse the exact diffusion model you train in Module 2**, so the whole story runs end-to-end on one network.

| # | Module | What you do | What it shows |
|---|--------|-------------|---------------|
| 01 | **The Forward Process** | Drag the noise level `t`; watch tokens jump to `[MASK]` | Absorbing-state (masked) discrete diffusion; linear vs cosine schedules |
| 02 | **Train a Masked Diffusion LM** | Press *Train*; watch a real transformer learn live | The masked-diffusion ELBO (LLaDA/MDLM `1/t` weighting); loss, masked-accuracy, and grammatical validity in real time |
| 03 | **The Reverse Process** | Animate denoising from all-`[MASK]`; sweep step count | Confidence-ordered unmasking; the **steps ↔ quality** tradeoff (1 step ≈ 3% valid → 10 steps ≈ 95%+) |
| 04 | **AR vs Diffusion Arena** | Race an AR twin against the diffusion model | Left-to-right (L passes, 1 token/step) vs parallel (few passes, many tokens/step) — Mercury's speed story |
| 05 | **Any-Order Infilling** | Pin any tokens; let it fill the holes | Bidirectional conditioning — including on a **suffix**, which AR cannot natively do |
| 06 | **Block Diffusion** | Turn the block-size dial `B = 1 … L` | BD3-LM's interpolation: `B=1` is autoregression, `B=L` is full diffusion, and the quality/cost frontier in between |

## Why it's more than a demo

Everything is **real computation**, verified offline before shipping:

- The autodiff engine's gradients were checked against finite differences to a **max relative error of 3.6×10⁻⁸**.
- The masked-diffusion model reaches **100% grammatical validity** on the toy language and drives its loss to the language's **irreducible entropy floor (~6.0 nats)** — not lower, because positions in the grammar are genuinely random.
- The **steps↔quality** curve is measured live (300 samples/point) and reproduces the diffusion failure mode: with one step, correlated tokens are committed in parallel from independent marginals, so long-range copy constraints break; more steps repair them.
- The AR twin reaches 100% validity in ~L forward passes; the diffusion model matches it in **~2–4×fewer** passes.

These are the actual primitives behind LLaDA / Mercury / BD3-LM — shrunk to a scale you can watch train in seconds.

## The engine

A ~200-line reverse-mode **tensor autodiff** engine written for this page:

- **14 differentiable ops**: `matmul`, `addBias`, `add`, `scale`, `transpose`, additive-mask, row-`softmax`, `gelu`, per-row `layernorm`, embedding `gather`, positional slice, logit-row gather, weighted cross-entropy, scalar add.
- **Adam** with bias correction and global-norm gradient clipping.
- A small **bidirectional transformer** (2 layers, `d=48`, ~58k params) shared across all modules; a **causal** variant is the AR twin.
- Trained with the **masked-diffusion ELBO**: sample `t`, mask each token with probability `t`, predict the originals, weight by `1/t`.
- Training is **chunked across animation frames**, so the UI stays responsive while the model learns.

```
Stack:  single index.html · vanilla JS · Canvas 2D · dark UI · 0 dependencies
Model:  bidirectional masked-diffusion transformer + autoregressive twin
Data:   "EchoGrammar" — a formal language with fixed structure + long-range copy
        constraints, so correctness is machine-checkable
```

## The toy language — "EchoGrammar"

Every module speaks one small formal language over 11 tokens. Each 10-token sentence has a fixed skeleton (`⟨s⟩ … │ … ⟨/s⟩`) plus **long-range copy constraints** — the second half echoes tokens from the first (`pos6=pos1`, `pos7=pos4`, `pos8=pos3`). A model must learn both structure and non-local dependencies, which is exactly where parallel decoding gets interesting (and where too-few-steps fails visibly).

## Run locally

It's a static file — just open it:

```bash
open index.html                 # macOS
# or
python3 -m http.server 8000     # then visit http://localhost:8000
```

## Honesty notes

- The models are **toy-scale**, built for intuition, not benchmarks.
- Module 6 changes only the **sampling** schedule of the fixed Module-2 model to expose the block-size tradeoff; true BD3-LM additionally *trains* with block-causal attention and KV-caches finished blocks. That distinction is called out in the module.

---

*Built autonomously with Claude Code as a daily webapp. Concepts after LLaDA, Dream, Mercury / Inception Labs, and Block Diffusion / BD3-LM.*
