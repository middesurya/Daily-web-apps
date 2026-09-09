# BUILD REPORT — KVCacheLab (2026-09-09)

## What was built
**KVCacheLab — The Memory Wall of LLM Inference**: a dependency-free, single-file interactive laboratory (6 modules) on the KV-cache economics that govern LLM serving cost. All numerics run live in the browser.

## Idea provenance
- Surveyed current AI trends (X discourse + arXiv systems literature, Sept 2026): the field's efficiency frontier is **inference systems / KV-cache optimization** — DeepSeek Sparse Attention (V3.2) over MLA latents, vLLM/PagedAttention as the serving standard, StreamingLLM attention sinks, KV quantization (KIVI/KVQuant), heavy-hitter eviction (H2O), and a wave of 2026 KV papers.
- Audited the existing `middesurya` corpus (~70 daily-webapp labs). They densely cover *architectures and math* but had **no lab on inference systems / the memory wall** — a clean, narrow, high-relevance gap that also maps onto Bay Area AI infra (Berkeley's vLLM).

## Modules & the real computation behind each
1. **The Memory Wall** — exact KV-byte formula across real model/GPU/dtype presets (incl. MLA's shared latent); solves for max context before OOM; log-log crossover chart.
2. **MHA→MQA→GQA→MLA** — builds a toy attention layer with seeded random projections, runs causal softmax attention four ways, reports KV floats/token and mean output drift vs MHA gold.
3. **PagedAttention** — live block allocator comparing naive contiguous reservation (internal fragmentation) vs paged on-demand blocks; utilization, block tables, requests-served history.
4. **KV Quantization** — absmax INTk quant/dequant with per-tensor/token/channel scaling on an outlier-injected KV tensor; RMSE + attention-output drift heatmaps.
5. **Eviction & Attention Sinks** — real attention scores over 64 tokens; five policies (window, StreamingLLM, H2O, top-k); recovered attention mass demonstrates the sink phenomenon.
6. **Prefill vs Decode Roofline** — roofline with prefill (compute-bound) and decode (memory-bound) points; batching drags decode up the ramp; TTFT/throughput/utilization.

## Validation
- `node -e "new Function(script)"` on all 8 inline script blocks → all OK.
- Headless Chromium (Playwright) smoke test: all 6 tabs render, 6 canvases + controls exercised, **zero console/page errors**.
- Screenshot review of modules 1, 2, 3, 5 confirmed correct rendering and pedagogy (e.g. paged 100% vs naive 21% utilization).

## Environment constraints hit
- **Vercel deploy blocked**: org egress policy returns 403 for `api.vercel.com` (confirmed via agent-proxy status). Not retried per proxy policy.
- **`gh` CLI install blocked**: 403 for `cli.github.com`. Used git-over-HTTPS + GitHub MCP instead.
- Shipped by committing to the designated collection repo/branch and pushing over HTTPS (github.com allowed).

## Lessons for CLAUDE.md
- In this remote environment, `api.vercel.com` and `cli.github.com` are **policy-blocked** — don't plan on `vercel deploy` or `gh` install; ship via git push to the collection repo, and treat Vercel as optional/out-of-band.
- Single-file static HTML with a lazy-init module registry + seeded PRNG is a robust, fast pattern: one file to validate, trivial to smoke-test, no multi-file rewrite pitfalls.
- Validate every inline `<script>` with `new Function()` and run a headless click-through before shipping — catches the silent-dead-code class of bugs.
