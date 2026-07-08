# LowBitLab — Low-Precision Deep Learning & Extreme Quantization Laboratory

> A zero-dependency, single-file laboratory for the science of **making neural networks smaller by using fewer bits**. Every number is quantized with a from-scratch floating-point rounder, and every network **trains live in your browser** on a hand-written MLP with manual backprop. No frameworks, no WebGL, no network calls.

The whole game of frontier AI in 2026 is being played in fewer bits. Models are memory- and bandwidth-bound, so the response across every Bay-Area lab and all over ML-X has been to shrink the numbers: **FP8** training is standard, **NVFP4 / MXFP4** pushes *training itself* into 4-bit on Blackwell, and Microsoft's **BitNet b1.58** ships a usable LLM whose every weight is just `{−1, 0, +1}`. This lab rebuilds those core techniques from scratch, small enough that the arithmetic stays legible.

**Live:** open `index.html` — that's the whole app.

---

## The six modules

A curriculum that climbs from the anatomy of a single number up to training a whole network in 4 bits.

| # | Module | What you do | The idea it teaches |
|---|--------|-------------|---------------------|
| 01 | **Number Formats** | Dissect FP32 → BF16 → FP8 → FP4 bit-by-bit; type a value and watch it snap to the nearest representable grid point | The range ↔ precision trade-off; why BF16 beat FP16 for training and why E2M1 keeps dynamic range INT4 lacks |
| 02 | **Weight Quantization** | Quantize a real weight matrix under symmetric/asymmetric, per-tensor/per-channel/per-block-MX schemes | The **outlier problem** — one large weight stretches the grid for everyone; the motivation for AWQ / SmoothQuant / per-channel scaling |
| 03 | **GPTQ** | Quantize a layer with an error-feedback loop that uses a calibration Hessian `H = XXᵀ` | Error redistribution (Optimal Brain Surgeon → GPTQ) beats round-to-nearest at the *same* bit-width, measured on held-out inputs |
| 04 | **BitNet b1.58** | Train a ternary `{−1,0,+1}` classifier on a real 2-D task with a straight-through estimator | log₂(3) ≈ 1.58 bits/weight; quantization-aware training keeps latent FP32 weights while the forward pass goes ternary |
| 05 | **FP4 Training** | Train *in* 4 bits with a true low-precision accumulator; watch it starve, then rescue it | Update **underflow** (`lr·∇` smaller than the grid step vanishes under round-to-nearest) and its two fixes: **stochastic rounding** and **FP32 master weights** |
| 06 | **Bits ↔ Quality Arena** | Sweep one trained network across every format; set a memory budget | The single frontier every technique lives on: bits per weight vs accuracy retained vs memory vs speed-up |

---

## Why it's more than a demo

Everything is **real computation**, verified end-to-end in a headless browser before shipping:

- **Number formats** are rounded by a from-scratch IEEE-style floating-point quantizer (sign / exponent / mantissa, subnormals, saturation) — the bit patterns and rounding errors shown are the real ones.
- **GPTQ** builds a real calibration Hessian, inverts it (Gauss–Jordan), takes its Cholesky factor, and runs the actual error-compensating sequential rounding — then measures layer output error `‖Wx − Ŵx‖²` on *fresh* inputs. It reliably beats round-to-nearest, and the advantage grows with feature correlation, exactly as the theory predicts.
- **BitNet** trains a genuine ternary net to ~95%+ on a 3-arm spiral using absmean scaling and a straight-through estimator.
- **FP4 training** is honest: with a stable low-precision grid and no master weights, round-to-nearest **stalls at ~33% accuracy** (updates underflow the 4-bit step), stochastic rounding recovers it to ~88%, and FP32 master weights track full precision exactly. The failure is monotone in bit-width — FP8 degrades far more gracefully than FP4 — which is *why* mixed-precision training and stochastic rounding exist.

These are the actual primitives quantization researchers use, shrunk to a scale you can hold in your head and watch run in seconds.

## The engine

Hand-written for this page, ~400 lines of numeric core:

- A **from-scratch floating-point quantizer** (`quantFloat` / `quantFloatSR`) for arbitrary `(exponent, mantissa)` formats, plus symmetric/asymmetric integer, ternary (BitNet absmean) and binary quantizers.
- A **tiny MLP** (`[2 → H → H → k]`, tanh, softmax cross-entropy) with **manual reverse-mode backprop**, refactored into `mlpGrads` / `mlpApply` so the same gradients drive full-precision, quantization-aware (STE), and true low-precision-accumulator training paths.
- Real linear algebra for GPTQ: matrix inverse + upper Cholesky of the inverse Hessian.
- All training is **chunked across animation frames** so the UI stays responsive while models learn.

```
Stack:  single index.html · vanilla JS · Canvas 2D · dark UI · 0 dependencies
Techniques: FP8/FP4/INT quantization · per-channel & MX block scaling · GPTQ/OBS
            · BitNet 1.58-bit · straight-through estimator · stochastic rounding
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

- Frantar et al., *GPTQ: Accurate Post-Training Quantization for Generative Pre-trained Transformers* (2022)
- Lin et al., *AWQ: Activation-aware Weight Quantization* (2023); Xiao et al., *SmoothQuant* (2022)
- Ma et al., *The Era of 1-bit LLMs: All Large Language Models are in 1.58 Bits* — BitNet b1.58 (2024)
- Gupta et al., *Deep Learning with Limited Numerical Precision* — stochastic rounding (2015)
- Open Compute Project, *Microscaling (MX) Formats* specification; NVIDIA, *NVFP4 / FP4 training on Blackwell* (2025–26)
- Micikevicius et al., *Mixed Precision Training* — FP32 master weights & loss scaling (2017)

---

*Part of a daily web-app series. Built 2026-07-08. MIT License.*
