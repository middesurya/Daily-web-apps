# dLLMLab — Diffusion Language Model Laboratory

> An interactive, zero-dependency laboratory for **diffusion language models** — LLMs that generate text by *denoising a whole sequence in parallel* instead of predicting one token at a time. A real masked-diffusion transformer **trains live in your browser** on a hand-written reverse-mode autodiff engine, then generates, infills, and races an autoregressive GPT. No frameworks, no WebGL, no network calls.

Next-token prediction is not the only way to build a language model. In 2025–26 a new class of models broke into the mainstream — **Inception Labs' Mercury** (Mercury 2 reached ~1,009 tok/s on a single Blackwell GPU in Feb 2026), **Google DeepMind's Gemini Diffusion** (~1,479 tok/s, ~5× Gemini 2.0 Flash-Lite), and the open **LLaDA 8B** (the first from-scratch diffusion LLM, matching LLaMA3 8B on MMLU). They share one idea: treat generation as **iterative denoising**, so the number of tokens is decoupled from the number of forward passes. This lab rebuilds that idea from scratch, small enough that the *mechanism* stays legible.

**Live:** open `index.html` — that's the whole app.

---

## The six modules

A curriculum: each module builds on the last, from the forward corruption process up to the speed/quality frontier that production dLLMs are tuned along.

| # | Module | What you do | The idea it makes concrete |
|---|--------|-------------|----------------------------|
| 01 | **The Forward Process** | Drag a corruption slider and watch tokens jump to an absorbing `░` state | Masked / absorbing-state discrete diffusion (D3PM, LLaDA): token survival = `1−t` |
| 02 | **Train a Diffusion LM** | Train a real bidirectional transformer live; watch loss fall and grammaticality climb | The LLaDA objective — cross-entropy on *masked* positions across all noise levels |
| 03 | **Parallel Denoising** | Start from all-`░` and watch the reverse trajectory crystallize as a grid | Generation = running the chain backwards; the whole row fills at once, not column-by-column |
| 04 | **Remasking Strategies** | Batch-compare confidence vs. random vs. block decoding | *Which* proposed tokens to commit is the heart of a diffusion decoder (confidence remasking, LLaDA) |
| 05 | **AR vs Diffusion Arena** | Race a causal GPT (8 passes) against the diffusion model (K passes) | Decoupling tokens from forward passes — the source of the "thousands of tokens/sec" headline |
| 06 | **Infilling & Scaling** | Pin any tokens and generate around them; measure the steps-vs-quality frontier | Bidirectional conditioning (infilling) + the speed/quality dial every dLLM ships with |

Modules 03–06 all reuse the single model you train in **02**, so the story is end-to-end on one network.

---

## Why it's more than a demo

Everything is **real computation**, verified offline before shipping:

- **Gradients are checked against finite differences** — every op (matmul, RMSNorm, single-head attention, GELU, gather, cross-entropy) matches central-difference numerical gradients to a max relative error of ~1e-7.
- **The model actually learns.** A ~40k-parameter, 2-layer transformer reaches **100% grammaticality** at 8 denoising steps after ~600 in-browser training steps, with cross-entropy ≈ 1.24.
- **The speed/quality tradeoff is real, not narrated.** Measured live: 8 steps → ~100% valid, 2 steps → ~60%, 1 step → ~35%. You can watch the frontier get measured in module 06.
- **Bidirectional conditioning works.** Pin a tech word like *"chip"* and the model infers the topic and completes the *whole* sentence in tech vocabulary (20/20 in offline tests) — a thing a left-to-right GPT cannot do natively.

The task is a small **topic-coherent grammar**: sentences `DET ADJ NOUN VERB DET ADJ NOUN .` where the two nouns and the verb must all belong to the same latent topic (*animal* vs. *tech*). Slot grammar is easy; the topic coupling forces the model to use bidirectional context — exactly the regime where parallel denoising and infilling matter.

## The engine

A compact reverse-mode **tensor autodiff** engine written for this page:

- **Differentiable ops**: `matmul`, `add`, `addBias`, `gather` (embeddings), `RMSNorm`, single-head scaled-dot-product `attention` (causal *or* bidirectional from one code path), `GELU`, masked/weighted `cross-entropy`.
- **Adam** with bias correction and weight decay; deterministic seeded RNG so every run is reproducible.
- **Two decoders from one architecture**: flip a single `causal` flag and the same transformer is either a diffusion denoiser (bidirectional) or an autoregressive GPT (causal, BOS-shifted) — which is what makes the module-05 arena a fair fight.
- Training is **chunked across animation frames**, so the UI stays responsive while the model learns.

```
Stack:  single index.html · vanilla JS · Canvas 2D · dark UI · 0 dependencies
Model:  2-layer bidirectional transformer · masked-diffusion (LLaDA) objective · ~40k params
Decode: confidence / random / block (semi-AR) remasking · conditional infilling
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

- Austin et al., *Structured Denoising Diffusion Models in Discrete State-Spaces (D3PM)* (2021)
- Lou et al., *Discrete Diffusion with Score Entropy (SEDD)* (2024)
- Nie et al., *Large Language Diffusion Models (LLaDA)* (2025)
- Arriola et al., *Block Diffusion: Interpolating Between Autoregressive and Diffusion Language Models (BD3-LM)* (2025)
- Inception Labs, *Mercury: Ultra-Fast Language Models Based on Diffusion* (arXiv 2506.17298, 2025; Mercury 2, 2026)
- Google DeepMind, *Gemini Diffusion* (2025)

---

*Part of a daily web-app series. Built 2026-06-27. MIT License.*
