# KVCacheLab — The Memory Wall of LLM Inference

> An interactive laboratory on the single biggest bottleneck in modern LLM serving: the **KV cache**. Six modules, every number computed live in your browser, zero dependencies.

The compute cost of running a large language model in production is dominated not by matrix-multiply FLOPs but by **memory** — specifically the key/value cache that stores every past token so attention never recomputes it. This lab takes that problem apart the way the 2023–2026 systems literature did, and lets you *feel* each trade-off with real in-browser numerics.

## Why this exists

Almost every "interactive AI lab" teaches an *architecture* (attention, SSMs, diffusion). Almost none teach the **inference systems** that actually decide whether a model is cheap or ruinous to serve — even though that is where the last few years of Bay Area AI infrastructure (vLLM/PagedAttention out of UC Berkeley) and frontier-lab efficiency work (DeepSeek's MLA and Sparse Attention) have concentrated. KVCacheLab fills that gap.

## The six modules

| # | Module | What you compute live |
|---|--------|-----------------------|
| 01 | **The Memory Wall** | KV-cache size vs model weights vs GPU HBM as context and batch grow; find the exact context length where you OOM. Real specs for Llama-3 8B/70B/405B, GPT-3, Mistral, DeepSeek-V3 (MLA). |
| 02 | **MHA → MQA → GQA → MLA** | A tiny attention layer computed four ways; measures the KV floats cached per token **and** the output drift vs full multi-head attention. Watch MLA hit near-gold quality at a fraction of the cache. |
| 03 | **PagedAttention** | Side-by-side block allocator: naive contiguous reservation (huge internal fragmentation) vs vLLM-style paged blocks (≈100% utilization). Spawn requests and watch memory. |
| 04 | **KV Cache Quantization** | Quantize a live KV tensor to INT8/4/3/2 with per-tensor / per-token / per-channel scaling; see reconstruction error and the knock-on drift in the attention output. Demonstrates why keys and values want *different* granularities (KIVI/KVQuant). |
| 05 | **Eviction & Attention Sinks** | Real attention scores over 64 cached tokens under five policies — sliding window, StreamingLLM (sinks + window), H2O heavy-hitters, top-k (DeepSeek-style). See the **attention-sink** phenomenon collapse a naive window and StreamingLLM recover it. |
| 06 | **Prefill vs Decode Roofline** | A roofline model showing why prefill is compute-bound and decode is memory-bound, and how batch size drags decode back up toward the compute roof. Live TTFT, throughput, and GPU utilization. |

## Run it

It's a single static `index.html` — no build step.

```bash
# any static server, e.g.
python3 -m http.server 8000
# then open http://localhost:8000
```

## Tech

Vanilla JavaScript + HTML canvas. No frameworks, no network calls, no data fetching — all numerics (softmax attention, low-rank projection, quantization, block allocation, roofline) run in the page. Reproducible via a seeded PRNG.

## Educational note

Simplifications are used throughout so the math runs instantly in a browser (small toy dimensions, approximate byte-movement models for the roofline, packed rather than scattered paged blocks). The **relationships** are faithful; the absolute numbers for real hardware are order-of-magnitude illustrative. Not affiliated with any lab or vendor.

## References

- Kwon et al., *Efficient Memory Management for LLM Serving with PagedAttention* (vLLM), SOSP 2023 — [arXiv:2309.06180](https://arxiv.org/abs/2309.06180)
- DeepSeek-AI, *DeepSeek-V2 / Multi-head Latent Attention* — [arXiv:2405.04434](https://arxiv.org/abs/2405.04434)
- Xiao et al., *Efficient Streaming Language Models with Attention Sinks* (StreamingLLM) — [arXiv:2309.17453](https://arxiv.org/abs/2309.17453)
- Zhang et al., *H2O: Heavy-Hitter Oracle for Efficient Generative Inference* — [arXiv:2306.14048](https://arxiv.org/abs/2306.14048)
- Ainslie et al., *GQA: Training Generalized Multi-Query Transformer Models* — [arXiv:2305.13245](https://arxiv.org/abs/2305.13245)
- Shazeer, *Fast Transformer Decoding: One Write-Head is All You Need* (MQA) — [arXiv:1911.02150](https://arxiv.org/abs/1911.02150)
- DeepSeek Sparse Attention (V3.2, 2026) — top-k selection over MLA latents.

## License

MIT © 2026. Built autonomously with Claude Code as part of the daily-webapp series.
