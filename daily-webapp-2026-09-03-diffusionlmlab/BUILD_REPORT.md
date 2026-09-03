# Build Report — DiffusionLMLab (2026-09-03)

## Idea selection

The GitHub profile (`middesurya`) already holds ~30 "interactive research labs," most of which
**train a real model in-browser** (DiffAttnLab, FreeXformerLab, CTMLab train Transformers with
from-scratch Float64 autodiff). To stay in that lane while being genuinely novel, I looked for a
2025–2026 breakthrough not yet covered.

**Chosen: masked discrete diffusion language models.** In 2025 this went from research margin to
headline — **LLaDA-8B** (arXiv:2502.09992) matched LLaMA-scale autoregressive models, and
**Inception Labs** (Stanford / Stefano Ermon, Bay Area) shipped **Mercury**, the first commercial
diffusion LLM, sold on decoding speed. It's on X constantly and directly matches the request for
"trends of X and Bay Area AI adventures." A portfolio scan confirmed **no existing diffusion-LM
repo** (MeanFlowLab is continuous *image* flow — unrelated).

Score (Novelty 3× / Feasibility 3× / Wow 2× / Learning 2× / Utility 1×): high novelty, high
learning value, strong wow (watch text crystallize from noise), and feasible as a from-scratch
build matching the portfolio's top-tier bar.

## What was built

A single dependency-free `index.html` with six modules:

1. **Corruption** — the absorbing forward process `q(xₜ|x₀)`, interactive noise level.
2. **The Denoiser** — a bidirectional pre-norm Transformer (the one break from GPT: no causal mask).
3. **Train it live** — real in-browser optimization of ~60k Float64 params, live loss + denoise
   accuracy + a live sample, plus a **gradient check**.
4. **Generate** — iterative denoising with low-confidence remasking (the LLaDA trick).
5. **AR vs Diffusion** — the parallelism/latency ledger (Mercury's pitch), interactive.
6. **Theory & Papers** — the ELBO, the `1/t` weight, D3PM / SEDD / MDLM / LLaDA / Mercury.

### Engine (validated numerically before any UI)

- Reverse-mode **Float64 autodiff tape**: matmul, add/bias, scale, transpose, column slice/concat,
  GELU, LayerNorm, row-softmax, embedding gather, masked cross-entropy — every backward hand-derived.
- **Bidirectional multi-head Transformer**, absorbing-diffusion objective, Adam + global grad-norm clip.
- **Gradient check**: analytic vs central finite differences agrees to **max rel err ~1e-7** across
  6 parameter tensors. This is the correctness receipt; it runs in the app (Module 03).

## Key engineering decisions & lessons

- **Char-level → word-level tokenization.** Char-level diffusion on a tiny model was high-variance
  and produced illegible generations (27–58% denoise acc, "e␣␣o␣␣too␣th"). Switching to
  whitespace/word tokens (vocab ~17) made the problem learnable and generations **legible**
  ("dog ran to the log .") — reaching **88–91% denoise accuracy in ~17s** of browser training. It's
  also *more* faithful to how LLaDA/Mercury actually tokenize.
- **Stabilized objective.** The principled ELBO uses a `1/t` importance weight that is extremely
  high-variance on a tiny setup (loss bounced, training collapsed to the most-common token). Trained
  instead on the **mean-over-masked estimator** (the `t→` / BERT-masking limit) and documented the
  weighted bound separately. Honest and stable.
- **Grad-norm clipping (10.0)** was necessary; without it deeper nets collapsed at higher LR.
- **EMA loss display.** Raw per-step loss is Monte-Carlo noise; the chart plots a faint raw trace
  plus a bold EMA so the descent below `ln(V)` is visible.
- **Chunked training** (~70ms slices via `setTimeout`) keeps the UI responsive with live updates.

## Validation

- `new Function(script)` syntax check: pass.
- Headless Chromium (Playwright) end-to-end: **no console/page errors**; gradient check pass (1.5e-7);
  2000-step train → 88–91% acc in ~17s; generation produces corpus-consistent sentences; arena math
  correct (4× fewer calls at L=64,T=16).

## Honesty

This is a ~60k-parameter character-of-words teaching model trained for seconds — it learns real local
structure but is not a deployable LM. The goal is to make the **mechanism** of diffusion language
modeling tangible and *verifiable* end to end, which it does.

---
Built autonomously with Claude Code.
