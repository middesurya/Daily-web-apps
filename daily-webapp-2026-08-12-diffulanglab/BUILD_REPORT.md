# BUILD REPORT — DiffuLangLab

**Date:** 2026-08-12
**Repo:** `daily-webapp-2026-08-12-diffulanglab`
**One-liner:** A real masked-diffusion language model (LLaDA/MDLM style) that trains live
in the browser on a hand-written Float64 autodiff engine, with 6 interactive modules.

## Why this idea

The daily-webapp series already covers ~50 ML/science "Lab" topics — transformers,
attention variants, SSMs (Mamba), optimizers (Muon), flow matching (MeanFlow), reasoning,
interpretability, alignment, neuromorphic, quantum, world models. A scan of
`github.com/middesurya` confirmed **nothing on non-autoregressive text generation**.

Diffusion language models (dLLMs) are the strongest uncovered, genuinely-trending niche:
- **On X / Bay Area AI:** Inception Labs' **Mercury** (first commercial dLLM) and
  **Mercury 2** (first *reasoning* dLLM, Feb 2026, 91.1 on AIME'25); **Gemini Diffusion**
  (Google DeepMind, ~1,500 tok/s); **LLaDA 2.x** (open, 800+ tok/s, ~150k monthly HF
  downloads). Inception was spun out of Stefano Ermon's Stanford lab — squarely Bay Area.
- **Scientifically breakthrough & out-of-the-box:** generation by *parallel denoising*
  instead of left-to-right prediction — a genuine paradigm shift, not an incremental tweak.

## What was built

Single 78 KB `index.html`, zero dependencies. Six curriculum modules:

1. **Trainer** — trains a real bidirectional masked-diffusion transformer; live loss curve,
   masked-acc tiles, and learned-vs-true transition heatmaps.
2. **Forward Corruption** — the absorbing-state masking process; `t` slider, schedule
   comparison, marginal-probability plot.
3. **Generation Theater** — reverse denoising with confidence remasking; step scrubber,
   per-token confidence shading, NFE + grammar-validity readouts.
4. **AR vs Diffusion Arena** — trains a causal AR twin; head-to-head NFE, bigram KL,
   validity, wall-time, and a forward-passes bar chart.
5. **Any-Order Infilling** — clamp any subset of positions; diffusion fills bidirectionally
   while the AR twin visibly collides with right-pinned tokens.
6. **The ELBO & Schedules** — the `1/t`-weighted NELBO, schedule/weight plots, and the
   three equivalent readings (absorbing diffusion / any-order AR / masked LM).

## Engine (the real substance)

- Reverse-mode Float64 autodiff over a creation-order tape: `matmul`, `addBias`, `add`,
  `scale`, `relu`, `transpose`, `softmaxRows`, `layernorm`, `embed`, a fused
  `maskedCE`, and an additive `causalMask`.
- Transformer: token + learned-positional embeddings → pre-LN blocks (bidirectional or
  causal self-attention + MLP) → LN → vocab head. Adam + global grad-norm clipping.
- Objective: LLaDA/MDLM masked-diffusion NELBO with the derived `1/t` weight.
- Sampling: confidence/random remasking, temperature, clamped-position infilling; plus a
  left-to-right AR sampler for the baseline.

## Verification (before shipping)

- **18/18 finite-difference gradient checks pass** (max rel err ~1e-8) — every primitive
  plus the full transformer end-to-end. Reproducible: `cd verify && node test.js`.
- **Convergence reproduced:** 71.3% masked-acc @ 50% mask, learned argmax-next matches the
  true ring exactly, clean infill.
- **Browser E2E** (Playwright/Chromium): all 6 modules exercised — train, generate, arena
  (incl. AR training), infill — with **zero console/page errors**.

## Bugs found & fixed during the build

1. **Param grads never zeroed** — the training tape only tracked intermediate nodes, so
   parameter `.grad` accumulated across steps → divergence, stuck at chance. Fix: explicitly
   `p.grad.fill(0)` for model params each step, plus global grad-norm clipping (the `1/t`
   weight is high-variance).
2. **Misleading transition probe** — the first learned-transition heatmap conditioned only
   on position 0 with everything else masked (a weak, high-mask regime) and looked flat.
   Fix: probe by revealing a real prefix and reading the next-position distribution,
   averaged over sequences — now the ring is unmistakable.
3. **Test RNG bug** — the softmax gradient check advanced a shared RNG between finite-diff
   evaluations, making the loss non-deterministic. Fix: fix the projection matrix outside
   the loss closure.
4. **Bar-chart label collision** in the arena; fixed with more headroom.

## Honesty notes

- The AR twin often shows *higher* per-step grammar validity but *worse* bigram KL — it
  under-samples rare transitions. The arena verdict states this rather than claiming
  diffusion "wins" outright; the real, defensible wins are **fewer forward passes** and
  **bidirectional infilling**.
- README metrics are stated as ranges reproducible by `verify/test.js`, not single
  cherry-picked runs.

## Stack

Vanilla HTML/CSS/JS. No build step, no framework, no CDN. `vercel.json` = static config
with `cleanUrls`. MIT.
