# DiffuLab — Discrete Diffusion Language Models Laboratory

> An interactive, zero-dependency laboratory for **diffusion language models** — the paradigm that generates
> text *all-at-once and in parallel* instead of one token at a time. A tiny masked-diffusion Transformer
> **trains live in your browser** on a hand-written tensor-autodiff engine, then generates by **iterative
> unmasking**. No frameworks, no WebGL, no network calls.

Autoregressive LLMs (GPT-style) write left-to-right, one token per forward pass. **Diffusion LMs** start from a
row of `[MASK]` tokens and denoise *every position at once* over a handful of steps — the idea behind
**Mercury** (Inception Labs, founded by Stanford's Stefano Ermon) and Google's **Gemini Diffusion**, which
reached **1000+ tokens/second** in 2025–26 by trading sequential decoding for parallel refinement. This lab
rebuilds the core mechanism from scratch, small enough that the *mechanism* stays legible.

**Live:** open `index.html` — that's the whole app. The engine lives in `core.js`.

---

## The six modules

A curriculum that builds from the corruption process up to constrained, fill-in-the-middle generation.

| # | Module | What you do | The idea it makes concrete |
|---|--------|-------------|----------------------------|
| 00 | **The Absorbing Process** | Drag the noise level `t` and watch tokens decay into `[MASK]` | Discrete diffusion = an *absorbing-state* Markov chain; its reverse is exactly mask-prediction (D3PM / SEDD / MDLM / LLaDA) |
| 01 | **Train the Denoiser** | Train a 2-layer bidirectional Transformer (~40k params) live | One loss — masked-token cross-entropy at a random mask rate — is *all* a diffusion LM learns. Watch grammar + a long-range agreement rule emerge |
| 02 | **Parallel Decoding** | Generate from all-`[MASK]` in `K` denoising steps; watch the unmask matrix | Predict every position, commit only the most confident, repeat. Fewer steps = faster but riskier — the whole speed story |
| 03 | **Diffusion vs AR Arena** | Race the diffusion model against an autoregressive twin trained on the same data | **NFEs** (forward passes) are the currency of latency: AR needs L, diffusion needs K ≪ L |
| 04 | **Confidence & Remasking** | Sweep `K = 1…8` and plot coherence vs cost | The steps↔quality Pareto front, and why confidence-ordered revelation beats committing blindly |
| 05 | **Infilling Superpower** | Clamp any subset of tokens and infill the rest | Bidirectional attention enables fill-in-the-middle that autoregressive models structurally cannot do — with a causal probe showing context steers the fill |

Modules 02–06 all reuse the single model you train in **01**; the arena trains an autoregressive twin from the
same code so the comparison is apples-to-apples on one architecture.

---

## Why it's more than a demo

Everything is **real computation**, verified offline before shipping (`node test.js`):

- The denoiser reaches **100% grammaticality** and **~100% mood→verb agreement** within a few hundred steps.
- **Parallel decoding** generates valid sentences in **4 forward passes** where the autoregressive twin needs
  **8** — a real, measured **2× NFE reduction** at matched quality.
- The **causal infilling probe** is perfect in both directions: clamp the subject adjective to *angry* and the
  infilled verb is aggressive (chased/feared/fought) ~100% of the time; clamp *happy* and it turns calm
  (liked/saw/watched) — a learned, long-range dependency recovered purely from masked-prediction training.

These are the actual primitives behind production diffusion LLMs — shrunk to a scale you can hold in your head
and watch train in seconds.

## The engine (`core.js`)

A compact, dependency-free deep-learning stack written for this app:

- **Reverse-mode autodiff** over 2-D matrices with a tape (`matmul`, `layernorm`, `gelu`, multi-head
  `attention` with optional causal masking, masked cross-entropy) — every gradient hand-derived.
- A **Transformer** (token + learned positional embeddings, pre-LN blocks, multi-head attention) that runs in
  **bidirectional** mode for diffusion or **causal** mode for the autoregressive twin from the same code path.
- **Masked / absorbing-state diffusion** training: sample a mask rate `t∼U`, corrupt, predict the originals.
- **Confidence-based iterative decoding** with a cosine reveal schedule, temperature sampling, and arbitrary
  token clamping for infilling.
- An **Adam** optimizer and a deterministic RNG for reproducible runs.

## The task it learns

A synthetic micro-grammar — small enough that "did it learn?" is checkable, rich enough to be non-trivial.
Sentences have the fixed shape `DET ADJ NOUN VERB DET ADJ NOUN .` with one hidden long-range rule: the
**subject's mood adjective constrains the verb** (`angry/fierce → chased/feared/fought`,
`happy/gentle → liked/saw/watched`). Grammaticality measures learned *structure*; mood-agreement measures a
learned *dependency across the sentence* — exactly what bidirectional attention should be good at.

## Run it

```
open index.html          # the app — trains in your browser, no build step
node test.js             # offline verification of training, generation & infilling
```

## Context — why diffusion LMs, why now

Through 2025–26 diffusion language models moved from academic curiosity (D3PM, SEDD, the MDLM and **LLaDA**
papers) to production infrastructure: **Mercury** (Inception Labs) for ultra-fast code generation and **Gemini
Diffusion** (Google DeepMind) at frontier scale, both leaning on *parallel* decoding for order-of-magnitude
latency wins over autoregressive serving. DiffuLab is a from-scratch, in-browser rebuild of that core idea.

*Built as a daily web app exploring the frontier of generative AI.*
