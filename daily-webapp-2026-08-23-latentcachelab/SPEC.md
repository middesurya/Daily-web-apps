# SPEC — LatentCacheLab

**Date:** 2026-08-23
**One-liner:** An interactive, dependency-free laboratory for KV-cache compression in LLM inference, centered on DeepSeek's Multi-Head Latent Attention (MLA).

## Why this idea (selection rationale)

The existing portfolio (github.com/middesurya) is a large series of in-browser **training-dynamics** labs — grokking, Mamba, MoE, KANs, flow matching, differential/free transformers, DeltaNet, etc. A survey of ~100 repos found **no lab on inference-time memory** and specifically **nothing on the KV cache or MLA**, despite MLA being *the* trending LLM-efficiency topic across X and the Bay Area labs in 2025–2026 (DeepSeek-V2/V3).

Scoring (Novelty ×3, Feasibility ×3, Wow ×2, Learning ×2, Utility ×1):

| Criterion | Note | Score |
|---|---|---|
| Novelty | Distinct axis (serving memory, not training); untouched niche | 5 |
| Feasibility | Attention + SVD + byte math all doable dependency-free | 5 |
| Wow | Live 56×–75× cache/serving gains; real attention maps | 4 |
| Learning | Teaches the single most important 2026 inference trick | 5 |
| Utility | Serving simulator reproduces real GPU-planning numbers | 4 |

## Scope

Six modules, single-page, tabbed:

1. **The KV Problem** — motivation + live cache-vs-context chart.
2. **Attention Zoo** — MHA/MQA/GQA/MLA with real attention maps + footprints.
3. **Latent Compression** — SVD + Eckart–Young rank-*c* error floor.
4. **Decoupled RoPE** — rotation viz + why decoupling is required.
5. **Serving Simulator** — model presets → cache/token, HBM capacity, users.
6. **Science & Trends** — mechanism, 2026 landscape, references.

## Correctness targets

- DeepSeek-V3 MLA preset must reproduce ≈ **70 KB/token** (61 layers, c=512, dᵣ=64, fp16 → 70,272 B). ✅
- Attention rows sum to 1 under causal masking. ✅
- Eckart–Young curve monotone non-increasing, →0 at full rank. ✅

## Non-goals

- No training of MLA weights (we show the *optimal* floor via SVD instead).
- No server, no network calls, no persistence.

## Tech

Vanilla HTML/CSS/JS, Canvas 2D. Files: `index.html`, `assets/{core,viz,modules,main}.js`, `assets/style.css`. Deploy as static (`vercel.json: {cleanUrls:true}`).
