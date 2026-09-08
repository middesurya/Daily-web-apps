# InferLab — The LLM Inference Systems & Tokenomics Laboratory

> Everyone learns how large language models are **trained**. Almost no one learns how they are **served** — yet serving is where the money, the latency, and the GPUs actually go. InferLab reverse-engineers the serving stack, one interactive instrument at a time.

**Zero dependencies. Single HTML file. Every number computed live from first principles.**

---

## Why this exists

The daily-webapp collection already has ~60 labs about *training* and model internals — attention variants, state-space models, KANs, diffusion, interpretability, optimizers, quantization, test-time compute. Not one covers the **systems layer of inference**: how a trained model is turned into a low-latency, high-throughput, economically viable service.

That layer is having its moment. "Inference is the new training" is the dominant thread on AI-Twitter/X in 2025–26, and the breakthroughs that made ChatGPT-scale serving affordable came out of a very specific place — **the Bay Area systems labs**:

- **PagedAttention / vLLM** — Kwon et al., **UC Berkeley Sky Computing Lab**, 2023. KV-cache waste dropped from 60–80% to under 4%; throughput jumped 2–4×.
- **Continuous (iteration-level) batching** — Orca, Yu et al., 2022; now table stakes across vLLM, SGLang, TensorRT-LLM, TGI.
- **The roofline model** itself — Williams, Waterman & Patterson, **UC Berkeley**, 2009 — the mental model this whole lab is built on.

InferLab makes that lineage tangible and playable.

## The six instruments

| # | Module | The idea it teaches |
|---|--------|---------------------|
| 01 | **Prefill vs Decode** | A generation is two workloads: a compute-bound prefill sprint (sets TTFT) and a memory-bound decode drip (sets TPOT). Watch one token cost as much bandwidth as a thousand. |
| 02 | **The Roofline** | Arithmetic intensity vs the hardware ceiling. Find the ridge point and see why decode at batch 1 can never touch peak FLOPs. |
| 03 | **PagedAttention** | Allocate the KV cache the naive contiguous way vs. in on-demand pages, and watch fragmentation collapse from tens of GB/request to under one block. |
| 04 | **Continuous Batching** | A live scheduler race: static batching (idle lanes waiting on the slowest sequence) vs. iteration-level batching (backfill freed lanes instantly). |
| 05 | **Parallelism** | Shard a model that won't fit on one GPU. Trade compute for all-reduce traffic across NVLink / PCIe / Ethernet and find where scaling dies. |
| 06 | **Tokenomics** | The frontier every AI timeline argues about: batch size ↔ per-user latency ↔ throughput ↔ **$/1M tokens**. Try to beat a published API price. |

## The physics (so you can check it)

All timings use the **roofline approximation** — step time ≈ `max(compute_time, memory_time)` — which predicts real serving behaviour to within a small constant factor.

```
KV cache / token   = 2 · n_layers · n_kv_heads · head_dim · 2 bytes   (fp16, K and V)
decode step time   ≈ (active_weight_bytes + batch · ctx · kv_per_token) / HBM_bandwidth
decode FLOPs       = 2 · active_params · batch
arithmetic intensity = FLOPs / bytes_moved      (decode ≈ batch;  prefill ≈ seq_len)
ridge point        = peak_FLOP/s / HBM_bandwidth
$ / 1M tokens      = ($/hr / 3600) / throughput · 1e6
```

**Model presets** carry real layer counts, GQA head configs and parameter budgets (Llama-3 8B/70B, Mistral 7B, Qwen2.5 32B, and DeepSeek-V3 as an MoE with 671B total / 37B active — which is exactly why MoE decode is cheap: you only stream the *active* params per token).

**GPU presets** carry published HBM bandwidth and dense FP16 peaks (RTX 4090, A100 80GB, H100 SXM, H200, B200) with rough rental $/hr.

Numbers are for *reasoning*, not a substitute for a profiler. Anything marked `≈` is illustrative.

## Run it

It's one static file — no build step.

```bash
# any static server works
python3 -m http.server 8000
# → http://localhost:8000
```

Or just open `index.html` in a browser.

## Tech

Pure HTML + CSS + vanilla JS. All rendering is hand-rolled `<canvas>` 2D. No frameworks, no fetch, no external assets — the entire lab is self-contained and works offline.

## License

MIT © [middesurya](https://github.com/middesurya). Part of the [Daily Webapp](https://github.com/middesurya) series — built autonomously with Claude Code.
