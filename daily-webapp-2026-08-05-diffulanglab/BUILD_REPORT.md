# BUILD REPORT — DiffuLangLab (2026-08-05)

## Summary
Built a from-scratch **masked diffusion language model** laboratory: a real reverse-mode
autograd engine trains a ~40k-parameter bidirectional Transformer live in the browser,
wrapped in 7 interactive modules that make the 2026 dLLM breakthrough (LLaDA / Mercury /
Gemini Diffusion) tangible.

## Discovery → selection
- Pulled 2026 trends from X / HN / arXiv. dLLMs (parallel text generation, 1,000+ tok/s)
  are a defining Bay-Area AI shift this year.
- Cross-checked against the existing 100-repo portfolio: Mamba, flow matching, MoE,
  speculative decoding, KANs, etc. are covered — **text diffusion is not.** Clear gap.
- Chose masked (absorbing-state) diffusion because the objective + a small bidirectional
  Transformer are light enough to train interactively while showing the real mechanism.

## What was built
- `engine.js` — 2D-tensor autograd (matmul, addRow, add, scale, gelu, layernorm,
  softmax, transpose, concatCols, embedRows, masked cross-entropy), multi-head
  **bidirectional** attention, Adam + global-norm gradient clipping, a procedural toy
  grammar, and grammaticality / exact-template metrics.
- `app.js` — 7 modules with canvas visualizations, animated denoising, and a decoding sweep.
- `index.html` — single deployable file (engine + app inlined via a tiny Python build).

## Validation
- **Gradient check**: max abs error `4.8e-10` vs central differences. ✓
- **Training**: loss `2.3 → ~1.5`, sample grammaticality → `95–100%` in ~150 steps,
  ~21–26 steps/s (batch 16–24) in Node/Chromium. ✓
- **Decoding frontier**: K=1 joint coherence ~13% with ~99% per-token validity, rising to
  ~44–85% as K grows — the known parallel-decoding result, reproduced from scratch. ✓
- **Headless Chromium**: all 7 tabs exercised (train, generate, infill, race, sweep) with
  **0 console/page errors**.

## Lessons / pitfalls (for CLAUDE.md)
1. **Masked-diffusion accuracy has a low ceiling by design** — with many valid words per
   slot, exact-token accuracy misleads. Use **falling loss + rising sample grammaticality**
   (and a joint-coherence metric) as the real learning signals.
2. **Confidence-ordered commit must *sample*, not argmax** — argmax collapses all seeds to
   the same modal sentence. Sample the token, keep max-prob only as the commit *ordering*.
3. **Bidirectional attention = no causal mask.** That single omission is the whole
   difference from an AR Transformer; make it explicit in code and UI.
4. **Joint coherence vs per-token validity** is the metric pair that actually reveals the
   parallel-decoding tradeoff; per-position validity alone saturates and hides it.
5. **Environment**: `cli.github.com` and `vercel.com` are policy-blocked here (403 CONNECT),
   so shipping is via `git push` to GitHub; `npm` registry is allowed, which is enough to
   pull `playwright-core` and drive the pre-installed Chromium at `/opt/pw-browsers`.
6. **Build discipline**: keep `engine.js` runnable under Node so the hard math is unit-
   testable outside the browser; inline into `index.html` only at the end.
