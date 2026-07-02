# KVCacheLab — The Memory of Attention

> An interactive, zero-dependency laboratory for the part of transformers nobody visualizes: the **KV cache** — the growing wall of keys and values a model must remember to generate each new token, and the single bottleneck that dominates the cost of serving LLMs. Every measurement in this app is computed **live in your browser** on a hand-written tensor-autodiff engine. No frameworks, no WebGL, no network calls.

**Live:** open `index.html` — that's the whole app.

Almost every ML explainer is about how transformers *train*. This one is about what happens at *inference*, in production, at scale — where a single decoding step of a long-context model can require reading **tens of gigabytes** of cached state. The last two years of systems research (PagedAttention, GQA/MQA, DeepSeek's Multi-head Latent Attention, KV quantization, StreamingLLM) are all attacks on this one problem. Here you operate each of them, on a transformer small enough to watch think.

---

## Why this, and why now

Inference memory is *the* 2026 frontier. GPUs are gated on KV-cache capacity, not FLOPs; serving frameworks live or die by how they manage it. The techniques below moved from papers to production in the span of this collection's lifetime — and none of the ~60 labs before it touched the systems/inference side. This lab fills that gap: it's the memory economics of attention, made legible.

## The six modules

The lab is a single argument built in six steps: memory *grows*, so you *share* it, *shrink* it, *page* it, *reuse* it, and finally *evict* it.

| # | Module | What you do | The result it reproduces |
|---|--------|-------------|--------------------------|
| 01 | **The Cache Grows** | Decode a real transformer token-by-token; watch the KV cache fill and the induction stripe form | Linear-memory caching turns O(t²) recompute into O(t) per step |
| 02 | **Sharing Heads** | Train MHA, GQA, MQA and DeepSeek-style **MLA** from scratch and compare | 2–4× cache cut at *zero* quality loss (GQA/MQA); 6× with MLA before it breaks |
| 03 | **Quantizing the Cache** | Squeeze cached K/V to 4/3/2 bits, with an optional random rotation | KV is far more quantizable than weights; 3-bit is lossless here |
| 04 | **Paging Memory** | Run vLLM's block allocator: contiguous reserve vs paged | Paging near-eliminates KV fragmentation, serving many more concurrent requests |
| 05 | **Prefix Sharing** | Build a RadixAttention tree of prompts with a shared system prefix | A shared prefix is computed once and reused — large prefill savings |
| 06 | **Infinite Context** | Slide the attention window; add StreamingLLM **sink** tokens | Naive eviction collapses the model; a few sink tokens stabilize it |

Modules **01, 03 and 06** all run on the *same* base transformer you train once. Module **02** trains four architectural variants for a true apples-to-apples comparison. Modules **04 and 05** are pure systems simulations — no network needed.

---

## The model is real

Press **Train base transformer**. A 2-layer, 4-head transformer (d=48, ~40k params) learns an **in-context copy** task: it sees a random sequence of distinct tokens, then the same sequence again, and must reproduce it. Solving this *requires* forming an **induction head** — a circuit that reaches back through the KV cache to a token's first occurrence and copies what followed. That reach-back is exactly why cache compression and eviction have teeth here: break the cache in the wrong way and the copy dies, measurably, in front of you.

Training groks to **100% copy accuracy** in a few seconds.

## Everything was verified before shipping

The numeric core was gradient-checked and the phenomena reproduced offline, in Node, before any UI was written:

- **Autodiff correctness** — analytic gradients match finite differences to `max|Δ| ≈ 3e-10`.
- **The task groks** — copy accuracy jumps from chance to 100% at a sharp phase transition (~step 400).
- **Compression preserves quality** — GQA-2 **100%** (2× smaller), MQA **100%** (4× smaller), MLA rank-8 **84%** (6× smaller), MLA rank-4 collapses (12× is too far).
- **KV is quantizable** — 3-bit stays lossless; 2-bit drops only to ~97%.
- **Eviction has a hard floor** — a sliding window narrower than the copy block collapses accuracy to chance, because the one key the induction head needs has been deleted; no attention sink can recover deleted information.

Then a headless-Chromium pass confirmed the built app trains, renders every module, and runs with **zero console or page errors** at both desktop and mobile widths. Every number you see is recomputed on your machine, now — nothing is baked in.

## The engine

A compact reverse-mode autodiff over 2-D `Float64Array` matrices, written from scratch:

- ops: `matmul`, `layernorm`, `gelu`, causal single-head `attention` (with its own softmax-Jacobian backward), column slice/concat, masked cross-entropy
- a full transformer forward supporting **MHA / GQA / MQA / MLA** through one code path
- an **Adam** optimizer and a chunked, `requestAnimationFrame`-driven trainer that keeps the UI responsive and animates the loss
- an inference forward that layers on sliding-window eviction, sink tokens, per-token K/V quantization, and a random-orthogonal rotation — while capturing attention maps and cached K for the visualizations

## References reproduced

PagedAttention — Kwon et al., *Efficient Memory Management for LLM Serving* (vLLM) · GQA — Ainslie et al. · Multi-head Latent Attention — DeepSeek-V2/V3 · KV-cache quantization / rotation — PolarQuant (AISTATS 2026), TurboQuant (ICLR 2026) · StreamingLLM attention sinks — Xiao et al. · RadixAttention — Zheng et al. (SGLang).

---

*Part of a daily series of from-scratch interactive laboratories on the science of modern machine learning. This one is about the systems side — where the models actually run.*
