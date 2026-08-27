# Build Report — KVCacheLab (2026-08-27)

## What was built

**KVCacheLab — The Memory Wall of LLM Inference.** A six-module interactive laboratory on the KV cache: the memory that fills GPUs, caps context length, and sets the cost per token in LLM serving. Every figure is computed live (real attention, real gradient descent, real quantization) on toy dimensions, zero dependencies.

Modules: (1) The Memory Wall calculator, (2) MHA→MQA→GQA grouped attention, (3) Multi-head Latent Attention with in-browser gradient descent, (4) Attention Sinks / StreamingLLM, (5) KV Cache Quantization, (6) Inference Economics ($/1M tokens).

## Idea selection

Reviewed the author's 100 most-recent GitHub repos before choosing. The portfolio is ~60 interactive "Lab" apps spanning AI *architecture*, *training*, and *interpretability* — but **none** covered the *inference systems* frontier. The KV cache was the defining AI-infrastructure story of 2025 (DeepSeek's MLA economics, long-context serving, attention sinks, FP8/INT4 cache quant), heavily discussed on X and across the Bay Area serving scene (vLLM, SGLang, TensorRT-LLM). It scored top on Novelty (uncovered systems angle) and Learning Value (explains the real economics of LLMs) while staying fully client-side feasible.

Scoring (weighted): Novelty 10·3 + Feasibility 9·3 + Wow 9·2 + Learning 10·2 + Utility 8·1 = **131/150**.

## Engineering notes / lessons

- **Split JS into per-module files** loaded via relative `<script src>` (not `fetch`), each self-registering with a tiny framework in `util.js`. Keeps the "no fetch for data" rule while staying maintainable. All data embedded as JS.
- **A pedagogical toy must actually reproduce the phenomenon.** The first attention-sinks model used high-dim random dot-product attention; mass leaked diffusely and *both* the windowed and windowed+sinks variants showed ~104% error — no contrast. Rebuilt it with an explicit, correct logit structure (fixed distance-independent sink logit + recency decay). Result: window-only 101% error vs. window+sinks 0% — the real StreamingLLM effect, unambiguous. **Verify the teaching claim numerically, not just that the code runs.**
- **Validated with headless Chromium (pre-installed at `/opt/pw-browsers/chromium-1194`)** — drove every slider to min/max, cycled every segmented control / select / checkbox, ran the MLA training loop. Zero page/console errors (only Google-Fonts `ERR_CONNECTION_RESET`, expected offline; fonts have fallback stacks). This caught the sinks-contrast bug and a hero-copy factual error (single-sequence cache is 0.30× weights, not "more than the model").
- **`node --check` on every JS file** before shipping. All passed.

## Deployment

- **GitHub:** committed to branch `claude/busy-franklin-xmou2a` of `middesurya/daily-web-apps` as subdirectory `daily-webapp-2026-08-27-kvcachelab/`, matching the repo's established one-subdir-per-build pattern.
- **Vercel:** this remote environment's network policy blocks outbound to `vercel.com` (403 CONNECT tunnel), so the CLI deploy could not run from here. The project is deploy-ready (`vercel.json` = `{"cleanUrls": true}`, static, no build) and can be shipped via Vercel's GitHub integration or a CLI run from an unrestricted network.

## Verification summary

| Check | Result |
|---|---|
| JS syntax (`node --check`, 8 files) | ✅ all pass |
| Headless render (6 modules, 4 canvases, 6 nav links) | ✅ |
| All controls stressed to extremes | ✅ no errors |
| MLA gradient descent converges (loss falls) | ✅ |
| Attention-sinks contrast correct | ✅ 101% vs 0% |
| Factual copy audit | ✅ corrected |
