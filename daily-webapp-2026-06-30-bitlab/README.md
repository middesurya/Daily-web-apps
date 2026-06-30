# BitLab — Extreme Quantization & Low-Bit LLM Laboratory

> An interactive, zero-dependency laboratory for the science of **making AI cheaper by using fewer bits**. The 2026 frontier isn't only larger models — it's the *precision wars*: ternary BitNet, NVFP4 on Blackwell, GPTQ/AWQ everywhere. This lab rebuilds those ideas from scratch, small enough that the mechanisms stay legible, and runs **all computation on-device** — including a real ternary network that **trains live in your browser**.

The "1-bit era" went from a 2024 paper to the dominant inference-efficiency thread on X and across Bay Area labs (Microsoft BitNet, NVIDIA NVFP4, the GGUF/`llama.cpp` quant ecosystem). BitLab is a hands-on tour of why a weight's *bit-width* is now as consequential as a model's *parameter count*.

**Live:** open `index.html` — that's the whole app.

---

## The six modules

A curriculum that climbs from the single quantization operation up to deployment economics.

| # | Module | What you do | The result it reproduces |
|---|--------|-------------|--------------------------|
| 01 | **Quantizer Bench** | Squeeze a weight distribution onto INT8 → INT4 → INT2 → ternary → binary grids | The accuracy/bits trade as RMSE & SQNR; BitNet's **absmean** ternary scale; why heavy tails wreck low-bit |
| 02 | **BitNet b1.58 Trainer** | Train an **FP32** and a **ternary {−1,0,+1}** MLP *simultaneously*, live | Native QAT with the **straight-through estimator**; **W1.58A8** (8-bit activations); ternary nearly matches FP32 |
| 03 | **Outlier Features** | Crank a few outlier channels and watch naïve INT8 collapse, then get rescued | Dettmers' **LLM.int8()** mixed-precision decomposition; the emergent-outlier phenomenon |
| 04 | **PTQ Arena** | Run **RTN vs GPTQ vs AWQ** for real on `Y = W·X`, scored on output error | Hessian error-feedback (GPTQ) and activation-aware scaling (AWQ) both beating round-to-nearest |
| 05 | **NVFP4 Microscaling** | Compare per-tensor INT4, block INT4, and **NVFP4** on uneven blocks | Two-level scaling (FP32 tensor × **FP8 block** scale) over **E2M1** elements; the pow-2 (MXFP4) penalty |
| 06 | **Precision Pareto** | Price a model × format × GPU: memory, GPU count, energy, accuracy | The deployment frontier; why **native QAT** ternary survives but **post-train** ternary collapses |

Modules 02 and 06 tell the same story from two ends: *why* you'd train natively in 1.58 bits, and *what* that buys you when you go to serve a 70B model.

---

## Why it's more than a demo

Everything is **real computation**, verified in a headless browser before shipping:

- **Module 02 trains two actual MLPs** by hand-written backprop — an FP32 baseline and a ternary net using the straight-through estimator (forward through the quantizer, gradient to a latent shadow weight). The ternary net reaches within a few points of FP32 on moons/spiral/circles/XOR.
- **Module 04 implements GPTQ and AWQ properly** — GPTQ inverts the activation Hessian `(XXᵀ)⁻¹` and does greedy column-wise error compensation; AWQ searches the per-channel scaling exponent α. Both measurably beat RTN on held-out activations.
- **Module 03** reproduces the outlier-feature failure mode and the LLM.int8() fix (typically a >10× error reduction by keeping <1% of columns in FP16).
- **Module 05** quantizes to genuine **E2M1** FP4 with FP8-rounded per-block scales and shows NVFP4 beating single-scale INT4.

These are the actual primitives the inference world runs on — shrunk to a scale you can hold in your head.

## The engine

A small, purpose-built numerics core (no libraries):

- **Quantizers**: symmetric integer (any bit-width), ternary absmean, binary sign-with-scale, E2M1 FP4, FP8/pow-2 scale rounding.
- **A manual-backprop MLP** (2 → H → H → 2, ReLU + softmax/CE) with quantization-aware forward and STE, chunked across animation frames so the UI stays responsive while it learns.
- **A Gauss–Jordan matrix inverse** powering a faithful GPTQ, plus an AWQ scale search.

```
Stack:  single index.html · vanilla JS · Canvas 2D · dark UI · 0 dependencies
Math:   QAT (STE) · GPTQ (Hessian) · AWQ · LLM.int8() · NVFP4/E2M1 microscaling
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

- Ma et al., *The Era of 1-bit LLMs: All Large Language Models are in 1.58 Bits* (Microsoft, 2024)
- Wang et al., *BitNet b1.58 2B4T Technical Report* (2025)
- Dettmers et al., *LLM.int8(): 8-bit Matrix Multiplication for Transformers at Scale* (2022)
- Frantar et al., *GPTQ: Accurate Post-Training Quantization for Generative Transformers* (2023)
- Lin et al., *AWQ: Activation-aware Weight Quantization for LLM Compression* (2024)
- NVIDIA, *Introducing NVFP4 for Efficient and Accurate Low-Precision Inference* (Blackwell, 2025–2026) · OCP Microscaling Formats (MXFP4)

---

*Part of a daily web-app series exploring the science behind modern AI. Built 2026-06-30. MIT License.*
