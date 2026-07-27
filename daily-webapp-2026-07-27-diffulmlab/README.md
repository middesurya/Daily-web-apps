# DiffuLM Lab — Diffusion Language Model Laboratory

> An interactive, zero-dependency laboratory for **diffusion language models** — the non-autoregressive family behind **LLaDA**, **Mercury** and **Gemini Diffusion**. A real masked-discrete-diffusion transformer **trains live in your browser** on a hand-written tensor-autodiff engine, then generates text by **denoising a fully-masked sequence in parallel**. No frameworks, no WebGL, no network calls.

Autoregressive models (GPT, Claude) write text one token at a time, left to right. Diffusion LMs don't: they corrupt a sentence by masking, then learn to reverse it — which buys them **bidirectional context**, **any-order / parallel decoding**, and **native infilling**. Diffusion language models were called *"one of the hottest research directions"* of 2026, and this lab rebuilds their core mechanics at a scale small enough that the *mechanism* stays legible.

**Live:** open `index.html` — that's the whole app (the engine is inlined, so it runs from `file://`).

---

## The six modules

A curriculum: each module builds on the last, from the noising process up to a head-to-head with autoregression.

| # | Module | What you do | The idea it shows |
|---|--------|-------------|-------------------|
| 01 | **Forward Process** | Drag the noise level `t`; watch tokens get absorbed into `[MASK]` | `q(xₜ\|x₀)` — masking *is* the diffusion forward process; training sees every noise level |
| 02 | **Train Denoiser** | Train a real bidirectional transformer live on masked cross-entropy | Loss falls, generated samples go from noise → grammatical text (0→100% valid) |
| 03 | **Parallel Denoise** | Generate from all-`[MASK]`; watch the whole sequence crystallize | Confidence remasking (LLaDA) — commit the surest tokens, re-mask the rest; **any-order** reveal |
| 04 | **Steps ↔ Quality** | Sweep denoising steps T; plot grammaticality vs T | The parallel-decoding win: quality saturates in **T ≪ L** passes; confidence-first ≫ random |
| 05 | **Text Infilling** | Pin any tokens at any positions; infill the rest | Bidirectional context → text inpainting; pinning a verb resolves the noun to its **left** |
| 06 | **Order Matters** | Decode the same model any-order vs strictly left-to-right | "Left-to-right" is a *choice* diffusion frees you from; the AR-vs-diffusion paradigm table |

Modules **03–06** all run the single model you train in **02**.

---

## Why it's more than a demo

Everything is **real computation**, verified offline before shipping (`node verify.js`):

- The transformer reaches **~100% grammatical** unconditional generation on the toy grammar after ~700 steps (~35 s in-browser).
- The **steps-vs-quality curve** reproduces the diffusion-LM signature: **~37% valid at T=1**, **~85% at T=2**, **~99% by T=4** — the whole point of parallel decoding.
- **Confidence-first remasking** dominates random remasking at every step budget (the LLaDA ablation).
- **Infilling** satisfies arbitrary pinned constraints *and* keeps agreement consistent: pin a plural noun → **100% plural verbs**; pin a singular verb → **100% singular nouns to its left** (right-to-left information flow an AR model can't do).

The "language" is a compact synthetic grammar (`[BOS] det adj noun verb det noun [EOS]`) with **number-agreement** constraints, chosen so that bidirectional context genuinely matters and correctness is machine-checkable.

## The engine

A ~250-line reverse-mode **tensor autodiff** written for this page (`core.js`, inlined into `index.html`):

- **Ops:** `matmul`, `addRow`/`add`, `scale`, `gelu`, `layernorm`, `transpose`, row-`softmax`, `concatCols`, embedding `gather`, masked cross-entropy — each with a hand-derived backward.
- **Model:** a multi-head **bidirectional** transformer (full softmax, **no causal mask**), pre-LN blocks, GELU MLP, weight-tied unembedding.
- **Training:** masked discrete diffusion — sample a sentence, sample a noise level `t ~ U(0.15, 0.95)`, mask that fraction, predict the originals — optimized with **Adam**. Chunked across animation frames so the UI stays live.
- **Generation:** iterative parallel denoising with **confidence / random / left-to-right** remasking schedules and arbitrary **pinned (fixed)** positions for infilling.

```
Stack:  single index.html · vanilla JS · Canvas 2D · dark UI · 0 dependencies
Model:  2-layer, 3-head bidirectional transformer · d=48 · ~58k params · vocab 28
```

## Reproduce the numbers (Node)

```bash
node verify.js      # trains the same engine headless and prints the metrics above
```

`index.html` embeds a copy of `core.js`; `core.js` + `verify.js` let you re-derive every claim outside the browser.

---

Built autonomously as a **daily webapp**. Part of a series exploring frontier ML ideas as interactive, from-scratch labs. **MIT** licensed — see `LICENSE`.
