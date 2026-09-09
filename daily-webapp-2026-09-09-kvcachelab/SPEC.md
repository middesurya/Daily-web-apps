# SPEC — KVCacheLab

## Idea selection (2026-09-09)

**Discovery signal.** Current AI discourse on X and in the arXiv systems literature is dominated by *inference efficiency*, not new architectures: DeepSeek-V3.2 / V4 shipping **native sparse attention** over MLA latents, a steady stream of 2026 KV-cache papers (SnapKV/RocketKV, self-indexing KV, CXL-disaggregated caches), and the continued centrality of **vLLM/PagedAttention** (UC Berkeley) in every serving stack.

**Gap analysis.** The existing `middesurya` daily-webapp corpus (~70 labs) covers architectures and math (attention variants, SSMs, diffusion, mech-interp, optimizers, geometry) extensively but contains **no lab on LLM inference systems / the KV-cache memory wall**. This is a genuinely open, narrow, high-relevance niche that also maps directly onto Bay Area AI infrastructure.

**Scoring** (Novelty 3× / Feasibility 3× / Wow 2× / Learning 2× / Utility 1×):
- Novelty: 5 — no inference-systems lab exists in the corpus; topic is bleeding-edge (DSA is 2026).
- Feasibility: 5 — all six modules reduce to small, exact browser numerics.
- Wow: 4 — the memory-wall crossover chart and the paged-vs-naive allocator are visceral.
- Learning: 5 — teaches the actual economics that govern LLM cost.
- Utility: 4 — directly useful mental model for anyone serving or sizing models.

## Scope

Single static `index.html`, vanilla JS + canvas, zero dependencies, six lazy-built modules behind a sticky tab bar. Seeded PRNG for reproducibility. Deployed on Vercel with `{"cleanUrls": true}`.

## Modules

1. **The Memory Wall** — parametric KV-bytes formula vs weights vs HBM; OOM finder.
2. **MHA→MQA→GQA→MLA** — real toy attention; cache floats vs output drift.
3. **PagedAttention** — naive-contiguous vs paged block allocator simulator.
4. **KV Quantization** — per-tensor/token/channel INTk quant with error + attention drift.
5. **Eviction & Attention Sinks** — five policies over real attention scores; recovered mass.
6. **Prefill vs Decode Roofline** — compute- vs memory-bound; batching lever.

## Non-goals

Not a real inference engine; toy dimensions; roofline byte-movement is approximate. Faithful in relationships, illustrative in absolute magnitudes.
