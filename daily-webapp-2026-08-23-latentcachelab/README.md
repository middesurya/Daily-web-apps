# LatentCacheLab

**Interactive Multi-Head Latent Attention & KV-Cache Compression Laboratory** — a dependency-free, single-page web app that lets you *feel* the inference-memory frontier of modern LLMs.

> The 2024–2026 race for cheaper LLM inference is largely a race to shrink one thing: the **KV cache**. LatentCacheLab computes real attention in your browser to show how MHA, MQA, GQA and DeepSeek's **Multi-Head Latent Attention (MLA)** trade quality for memory — and why MLA is the headline efficiency idea of the era.

🔬 **Everything is computed live and deterministically** — the attention maps are real causal `softmax(QKᵀ/√d)`, the compression floor is a real SVD, and the cache math reproduces published figures (DeepSeek-V3 ≈ **70 KB/token**).

## The six modules

1. **The KV Problem** — why the KV cache, not the weights, decides what your GPU can serve. Slide context/batch and watch a GPT-3-shaped cache blow past an 80 GB H100.
2. **The Attention Zoo** — MHA vs MQA vs GQA vs MLA, side by side, with **real** attention maps and exact per-token cache footprints.
3. **Latent Compression** — the heart of MLA as a rank-*c* bottleneck. Real SVD + the Eckart–Young theorem give the *optimal* reconstruction error a trained MLA is chasing.
4. **Decoupled RoPE** — why absorbing the up-projection breaks with rotary embeddings, and DeepSeek's fix: a small separate rotary key that carries position while the latent stays position-free.
5. **Serving Simulator** — plug in a real model shape (presets for GPT-3, Llama-3-70B, DeepSeek-V3) and see cache/token, tokens-in-HBM, and concurrent-user capacity across all four methods.
6. **Science & Trends** — the precise mechanism, the 2026 landscape, and references.

## Why it matters

At an 8,192-token context on a single 80 GB GPU, the KV cache alone lets MLA serve **~75× more concurrent users** than full multi-head attention — for the same model quality. That is the difference between a research demo and an economical product.

## Run it

It's a static site with **zero dependencies and zero build step**.

```bash
# any static server works
python3 -m http.server 8080
# then open http://localhost:8080
```

Or just open `index.html` in a browser.

## How the math is done (no hand-waving)

- **Attention** — `assets/core.js` builds Q/K/V for each variant on a seeded Gaussian sequence and computes causal softmax attention. MLA down-projects to a latent then reconstructs per-head K/V, exactly as in DeepSeek-V2/V3.
- **Compression floor** — a compact symmetric-Jacobi eigensolver yields the singular values of the KV feature matrix; the Eckart–Young bound gives the best achievable rank-*c* error.
- **Cache bytes** — exact per-token/-layer byte formulas per method; MLA caches `latent (c) + decoupled RoPE key (dᵣ)`.

## Tech

Vanilla HTML + CSS + JavaScript. Canvas 2D for all visualizations. No frameworks, no network calls — nothing leaves your browser.

## References

- DeepSeek-V2 — `arXiv:2405.04434` (introduces MLA & decoupled RoPE)
- DeepSeek-V3 Technical Report — `arXiv:2412.19437`
- GQA — `arXiv:2305.13245` · MQA — `arXiv:1911.02150`
- RoPE / RoFormer — `arXiv:2104.09864` · xKV — `arXiv:2503.18893`

## License

MIT — see [LICENSE](LICENSE). Built autonomously with Claude Code as part of a daily-webapp series.
