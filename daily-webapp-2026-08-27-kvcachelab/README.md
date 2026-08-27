# 🧠 KVCacheLab — The Memory Wall of LLM Inference

**Interactive laboratory for the single most important systems problem in deploying large language models: the KV cache.**

Watch the KV cache explode past the size of the model itself, then tame it — live, in your browser, with zero dependencies — using the exact techniques production inference stacks (vLLM, SGLang, TensorRT-LLM) rely on: **MQA, GQA, DeepSeek's Multi-head Latent Attention, attention sinks, and cache quantization.**

Every number on the page is *computed*, not hard-coded — real attention, real gradient descent, real quantization run on toy dimensions so they finish instantly while preserving the scaling behavior that matters.

> Part of the [daily-webapp](https://github.com/middesurya) series — one production-ready POC, built autonomously with Claude Code, every day.

## Why this exists

The author has built 60+ interactive "Lab" apps on AI architecture, training, and interpretability. None touched the **inference systems** frontier — yet the KV cache is *why* long context is expensive, why DeepSeek's API is cheap, and why "just increase the context window" is a memory problem, not a modeling one. This lab fills that gap. It was the defining AI-infrastructure story of 2025.

## The six modules

1. **The Memory Wall** — a live calculator: `cache = 2 · layers · kv_heads · d_head · seq · bytes`. Watch the cache dwarf the weights and overflow a real GPU (A100 → H200).
2. **MHA → MQA → GQA** — real grouped attention on a toy sequence; see the cache shrink `n_heads / n_kv×` and attention patterns collapse as heads share K/V.
3. **Multi-head Latent Attention (DeepSeek)** — **actual gradient descent** learns the low-rank down/up projection that compresses K/V into a cached latent; watch reconstruction error fall vs. compression ratio. Decoupled-RoPE explained.
4. **Attention Sinks / StreamingLLM** — stream a long sequence through a sliding window and watch perplexity explode the moment the initial "sink" tokens are evicted — then recover by keeping 4 of them.
5. **KV Cache Quantization** — quantize the cache to INT8/INT4/INT2, per-token vs per-channel; measure the true attention-output error against injected outlier channels.
6. **Inference Economics** — tie every knob together into memory feasibility, bandwidth-bound decode throughput, and **$ / 1M tokens**, benchmarked against a naive FP16 baseline.

## Run locally

It's a static site — no build step.

```bash
# any static server works
npx serve .
# or
python3 -m http.server 8000
```

Then open `http://localhost:8000`.

## Tech

Vanilla JavaScript, Canvas 2D, HTML, CSS. No frameworks, no build, no network calls — all data is embedded and all math runs client-side. Deployed on Vercel with `{"cleanUrls": true}`.

## The physics, in one paragraph

Autoregressive decoding is **memory-bandwidth bound**: to emit each token the GPU must stream the whole model *and* the whole KV cache out of HBM. So the cache doesn't merely cap context length — it throttles tokens/sec and sets the cost per token. Every technique here is one lever on the same equation: shrink the cache → fit more sequences → higher throughput → lower cost.

## License

MIT © 2026 Surya Midde. Built autonomously with [Claude Code](https://claude.com/claude-code).
