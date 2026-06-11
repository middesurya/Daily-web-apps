# DiffusionLM Lab — watch language crystallize from noise

> An interactive, zero-dependency laboratory for **diffusion language models** — the 2026 breakout
> that generates text **in parallel** instead of one token at a time. A real masked-diffusion
> transformer **trains live in your browser** on a hand-written tensor-autodiff engine, then you watch
> sentences precipitate out of pure `[MASK]` noise. No frameworks, no WebGL, no network calls.

Autoregressive LLMs (GPT, Llama, Claude) write strictly left-to-right, one token per forward pass.
**Diffusion language models** broke into the mainstream in 2025–26 — Inception Labs' **Mercury 2** hit
*1,009 tokens/second* on a single Blackwell GPU (Feb 2026, ~5× faster than comparable autoregressive
models), Stanford-spun **LLaDA 2** crossed ~150k monthly downloads, and **Gemini Diffusion** went
commercial. They start from a sentence of all-`[MASK]` and **denoise every position at once**. This lab
rebuilds that idea from scratch, small enough that the *mechanism* stays legible.

**Live:** open `index.html` — that's the whole app.

---

## The six modules

A curriculum: each module builds on the last, and modules 3–6 reuse the model you train in module 2.

| # | Module | What you do | The result it reproduces |
|---|--------|-------------|--------------------------|
| 1 | **Forward process** | Drag a noise dial and watch a sentence dissolve into `[MASK]` | Absorbing-state (D3PM/LLaDA) discrete diffusion — the categorical analogue of Gaussian blur |
| 2 | **Train the denoiser** | Train a bidirectional transformer with the LLaDA `1/t`-reweighted masked-diffusion loss | Loss falls, samples sharpen from gibberish to **~95% grammatical** in ~500 steps, live in-page |
| 3 | **Denoising theater** | Watch a step×position grid as a sentence crystallizes out of noise, in parallel | Confidence-first / remasking decoding (MaskGIT, LLaDA); easy tokens commit first, hard ones last |
| 4 | **Decoding lab** | Sweep steps × temperature; map the quality/parallelism frontier | The **independence failure**: at 1 step, long-range agreement collapses toward 50% chance |
| 5 | **Infilling** | Clamp any words; the model fills the rest from context on *both* sides | Free fill-in-the-middle — the diffusion superpower behind dLLM editing & code-infill |
| 6 | **Diffusion vs autoregressive** | Train a GPT-style causal baseline on the same data, head-to-head | Speed (K steps vs L passes), and the things each one *cannot* do |

---

## Why it's more than a demo

Everything is **real computation**, verified offline before shipping. On the toy-English task
(subject–verb number agreement — a genuine long-range dependency):

- The diffusion model reaches **~95–97% grammatical** samples while staying **diverse** (~50/60 unique).
- **Decoding is a dial, not a constant.** At the sweet spot (≈5 steps, temperature ≈0.3) it hits **~99%**;
  at 1 parallel step, subject and verb are sampled *independently* and agreement drops toward **chance** —
  the central open problem in diffusion-LM sampling, made measurable.
- **Infilling exploits both-sided context.** Pin the subject `robots` (plural) and the model fills a
  **plural verb every time**; pin the *verb* plural and it back-fills an agreeing subject **100%**.
- **The autoregressive baseline** (same architecture, causal mask, next-token loss) is the quality
  benchmark — **100% grammatical** in free generation — but when you pin a future verb it agrees only
  **~71%** of the time, because it must commit the subject *before it ever sees the verb*. It also needs
  **L sequential forward passes** to diffusion's handful.

These are the actual primitives diffusion-LM researchers use — shrunk to a scale you can watch train in
seconds and reason about in your head.

## The engine

A ~120-line reverse-mode **tensor autodiff** engine written for this page:

- **Differentiable ops**: `matmul`, `matmulᵀ`, bias-add, residual add, scale, `gelu`, masked row-`softmax`,
  `layernorm`, column slice/concat (for multi-head attention), embedding gather, and a masked,
  `1/t`-weighted cross-entropy.
- **Adam** optimizer with bias correction.
- A **bidirectional transformer** denoiser (multi-head self-attention, no causal mask) — and the *same*
  code path with a causal mask becomes the **autoregressive baseline** for module 6.
- The **MaskGIT/LLaDA confidence-remasking sampler** with a cosine reveal schedule, temperature, and
  optional clamping for infilling.
- Training is **chunked across animation frames**, so the page stays responsive while the model learns.

```
Stack:  single index.html · vanilla JS · Canvas 2D · dark UI · 0 dependencies
Model:  bidirectional transformer · d=64 · 4 heads · 2 layers · ~104k params · trained in-browser
Tasks:  Toy English (subject–verb agreement) · Dyck-6 balanced brackets (hard mode)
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

- Austin et al., *Structured Denoising Diffusion Models in Discrete State-Spaces* (D3PM), 2021
- Nie et al., *LLaDA: Large Language Diffusion Models*, 2025
- Sahoo et al., *Simple and Effective Masked Diffusion Language Models*, 2024
- Chang et al., *MaskGIT: Masked Generative Image Transformers*, 2022
- Inception Labs, *Mercury / Mercury 2* — diffusion LLMs, 2025–2026; Google, *Gemini Diffusion*, 2025

---

*Part of a daily web-app series. Built 2026-06-11. MIT License.*
