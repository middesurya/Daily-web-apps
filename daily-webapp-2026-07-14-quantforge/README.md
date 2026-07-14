# QuantForge — Low-Precision AI & Extreme Quantization Laboratory

> An interactive, zero-dependency laboratory for the science of **making models small**: the number formats, quantization algorithms, and quantization-aware training that let 2026's frontier models fit in memory and sip energy. Networks **train live in your browser** on a hand-written autodiff engine; every float format is decoded exactly. No frameworks, no WebGL, no network calls.

The story of 2026 AI is not "bigger" — it's **narrower and cheaper**. FP4 *training* landed on NVIDIA Blackwell via **MXFP4/NVFP4 microscaling**; **BitNet b1.58** showed that ternary {−1, 0, +1} weights can match full-precision accuracy while turning matrix multiplies into additions. QuantForge rebuilds that stack from the bit up, small enough that the *mechanisms* stay legible.

**Live:** open `index.html` — that's the whole app. Keys `1`–`6` switch modules.

---

## The six modules

| # | Module | What you do | The result it makes concrete |
|---|--------|-------------|------------------------------|
| 01 | **Number Formats** | Type any value; watch FP32 → BF16 → FP16 → FP8 (E4M3/E5M2) → FP4 (E2M1) try to represent it | The exact sign/exponent/mantissa bits, nearest representable value, and the **range ↔ precision** tradeoff between exponent and mantissa bits |
| 02 | **Post-Training Quantization** | Train a real FP32 classifier, then round its weights to N bits with per-tensor, per-channel, or GPTQ-style error feedback | The **decision boundary corrodes** as bits drop; per-channel scales and error feedback claw accuracy back; the accuracy-vs-bits **cliff** |
| 03 | **Microscaling FP4** | Quantize a real weight vector with a shared scale per block of 32 (MXFP4 / NVFP4) | Why a lone outlier wrecks per-tensor FP4, and how **block-local scales** absorb it — the format that made FP4 training work |
| 04 | **BitNet b1.58 (live QAT)** | Train a ternary-weight network with a straight-through estimator, side-by-side with FP32 | The weight histogram resolving onto **three levels** {−β, 0, +β}, accuracy tracking FP32 within a point or two, MACs becoming **adds** |
| 05 | **Memory & Energy Arena** | Configure a transformer; compare weight memory, KV-cache, and energy at each precision | Why **W4A8** and FP4 dominate deployment; what actually **fits in 24 GB**; how KV-cache grows with context |
| 06 | **Precision Scaling Laws** | Fix a memory budget; find the compute-optimal bit-width | The **~4-bit floor** for naive quantization, and how QAT opens a second basin at **1.58-bit** |

Modules **02** and **04** train genuine networks with hand-derived backprop; **04** reuses the same initialization for the FP32 and ternary runs so the comparison is honest.

---

## Why it's more than a demo

Everything is **real computation**, verified in a headless browser before shipping:

- **The float codecs** implement IEEE-style decoding with correct subnormal and rounding-carry handling. FP8 E4M3 represents `0.8125` exactly (`0 0110 101` = 1.625 × 2⁻¹); FP4 E2M1 rounds it to `1.0` at 23% relative error — both exact against a reference decode.
- **Post-training quantization** holds **~98–99%** of the FP32 baseline at 4-bit with per-channel scaling on two-moons, and the sweep reproduces the sub-4-bit accuracy cliff.
- **The BitNet run** reaches **FP32-level accuracy with genuinely ternary weights** (~30% of them driven to exact zero by the absmean deadzone) — the core BitNet b1.58 result, trained in seconds.
- **The scaling-law model** produces an interior optimum near **3.6 bits** for post-training quantization that slides to **~1.5 bits** once QAT recovery is enabled — matching the frontier consensus that 4 bits is the naive floor and QAT is what pushes below it.

These are the actual primitives efficient-inference researchers use — shrunk to a scale you can hold in your head and watch train live.

## The engine

A single `index.html` (~900 lines of vanilla JS) containing:

- a seeded **mulberry32** RNG so every run is reproducible;
- a minimal **matrix / MLP** with hand-written backprop and an optional weight-quantization hook for QAT (straight-through estimator);
- **exact low-precision codecs** — parametric float formats `(ebits, mbits, bias)`, symmetric integer, and ternary — with block-wise microscaling;
- retina-aware **canvas** plotting helpers.

No build step, no dependencies, no telemetry. View source and read the whole thing.

---

## Context — the 2026 low-precision frontier

- **BitNet b1.58** (Microsoft) — ternary weights, 1.58 bits, near-FP accuracy, multiply-free inference.
- **MXFP4 / NVFP4** — microscaling 4-bit floats with per-block shared scales; the format behind 4-bit *training* on NVIDIA Blackwell.
- **GPTQ / AWQ** — post-training quantization with error feedback and activation-aware scaling.
- **Precision scaling laws** (Kumar et al., 2024) — lower-precision weights have fewer *effective* parameters; there's a compute-optimal bit-width.

Part of the **daily-webapp** series — one interactive, scientifically-grounded lab per day, built end-to-end with Claude Code.

*Built 2026-07-14.*
