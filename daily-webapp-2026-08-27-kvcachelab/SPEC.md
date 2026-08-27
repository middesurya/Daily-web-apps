# KVCacheLab — Interactive LLM Inference Memory & KV-Cache Compression Laboratory

**Date:** 2026-08-27
**Tagline:** The memory wall of LLM inference, made tangible. Watch the KV cache explode, then tame it with MQA, GQA, DeepSeek's Multi-head Latent Attention, attention sinks, and cache quantization — all computed live in your browser, zero dependencies.

## Why this idea (novelty vs. prior builds)

The author has shipped 60+ interactive "Lab" apps covering attention *architecture* (Differential Transformer, DeltaNet, Mamba/SSM), *training* (Muon, grokking, BitNet), and *interpretability* (superposition, circuit tracing, MechInterpLab). **None** covers the single most important *systems* problem in deploying LLMs: the **KV cache** and the memory wall of autoregressive inference.

This is the defining AI-infrastructure story of 2025 — DeepSeek's cheap inference (Multi-head Latent Attention), the race for long context, attention sinks / StreamingLLM, and FP8/INT4 cache quantization. Heavily discussed on X and across the Bay Area serving/inference scene (vLLM, SGLang, TensorRT-LLM). It is scientific (linear algebra, low-rank compression, quantization error), narrow, breakthrough-driven, and genuinely uncovered.

## Scoring

- Novelty (3x): 10 — systems/inference angle never touched across 60+ builds
- Feasibility (3x): 9 — all math (attention, low-rank projection, quantization) runs in vanilla JS
- Wow Factor (2x): 9 — watch GBs of cache appear/vanish, live attention-sink perplexity spikes
- Learning Value (2x): 10 — teaches the actual economics of why LLMs cost what they cost
- Utility (1x): 8 — a real inference-cost calculator engineers can use

## Modules

1. **The Memory Wall** — live KV-cache size calculator. cache = 2·L·layers·kv_heads·d_head·bytes. Sliders for context length, model preset. Watch cache dwarf model weights; see where it OOMs a given GPU.
2. **MHA → MQA → GQA** — set query-heads vs kv-heads groups; compute real grouped attention on a toy sequence; see the cache-reduction / expressivity tradeoff.
3. **Multi-head Latent Attention (MLA)** — DeepSeek's low-rank KV compression. Learn (gradient descent, in-browser) down/up projection matrices on toy activations; cache only the latent; measure reconstruction error vs. compression ratio; decoupled-RoPE explainer.
4. **Attention Sinks / StreamingLLM** — stream a long sequence through a sliding window; watch perplexity blow up when the first tokens are evicted, and recover when "sink" tokens are kept. Live attention-mass-on-token-0 visualization.
5. **KV Cache Quantization** — quantize the cache to FP8 / INT8 / INT4, per-token vs per-channel; measure attention-output error vs memory saved. Interactive precision.
6. **Inference Economics** — combine every knob (variant, latent dim, quant bits, batch, context, GPU) into a roofline-style throughput + $/1M-token estimate. The payoff calculator.

## Tech

Single-page static site: `index.html` + `styles.css` + `app.js` (+ per-module JS). Vanilla JS, Canvas 2D, no build, no fetch, no external libs. `vercel.json = {"cleanUrls": true}`. Deploy to Vercel, open-source MIT on GitHub.
