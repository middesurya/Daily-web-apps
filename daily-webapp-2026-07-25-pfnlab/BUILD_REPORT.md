# Build Report — PFNLab (2026-07-25)

## Idea selection

Scanned the existing `github.com/middesurya` portfolio first (~50 repos). It is dominated by in-browser
"train-a-model" ML/physics **Labs**: mechanistic interpretability appears **three times** (MechInterpLab,
superposition-lab, circuittracelab), grokking twice, plus CTMs, TRMs, energy-based models, flow matching, Muon,
BitNet, diffusion LMs, MoE, SSMs, and many math/physics theory labs. To honor "no similar projects / narrower niche /
out-of-the-box," the topic had to be **absent** from that set.

Trend scan (X / Hacker News / web, July 2026) surfaced a strong candidate: **tabular foundation models**. SAP
acquired **Prior Labs** (TabPFN) in July 2026; TabPFN's *Nature* 2025 result is a genuine breakthrough. It is a
foundation model that **isn't an LLM** — completely absent from the portfolio (no tabular ML, no in-context Bayesian
inference, no PFN). The deep hook — *in-context learning = amortized Bayesian inference* — is verifiable against a
closed-form ground truth, which fit the "solid, not simple" bar.

Score: Novelty ★★★ (new to portfolio, hot acquisition), Feasibility ★★★ (GP posterior is closed-form → exact
verification), Wow ★★★ (NN matches analytic Bayes with 0 test-time steps), Learning ★★★, Utility ★★.

## What was built

A single self-contained `index.html` with a hand-written reverse-mode autodiff engine and a real cross-attention
**Prior-Data Fitted Network**. Six modules: The Prior, Meta-Train (live), One Forward Pass = Bayes (centerpiece),
No Gradient Descent, Attention = Adaptive Kernel, Uncertainty & Calibration.

## Verification (all real computation)

- Autodiff gradient check vs finite differences: **1.5e-11** max error.
- Exact GP posterior via Cholesky — recovers context labels, correct predictive variance.
- Shipped checkpoint (64d · 3L · 4H, 2 600 meta-steps): PFN↔GP mean **r=0.982**, variance **r=0.954**, RMSE **0.132**.
- Browser (Playwright/Chromium): 0 console errors across all modules; live centerpiece **r=0.991**, calibration max
  miscalibration **4.2%**; live meta-train drops NLL from ~3 → ~1.6 in 144 steps.

## Pitfalls hit & lessons

1. **First checkpoint was too weak** (mean r=0.88, var r=0.64). Fix: bigger model (48→64d, 2→3 layers, 2→4 heads),
   cosine LR decay 3e-3→3e-4, 900→2 600 steps, wider context range. Result: r=0.98. *Uncertainty (log-variance) needs
   more capacity/steps than the mean to calibrate.*
2. **Inline the checkpoint, never fetch.** 821 KB JSON injected into HTML at build time by `build.js` → 880 KB
   single file, no runtime network (per the static-app rule).
3. **Validate every inline `<script>`** with `new Function(src)` in the build step; a syntax error in dead code
   silently breaks the whole page.
4. **Removed dead code** (a redundant MLP line draw; junk vars in the calibration loop) before shipping.
5. Attention viz: stash the last-layer head-0 attention during `forward`; the single query token is row `n` in the
   `[N × n]` map (row-major index `n*n + j`).

## Time

~1 hour. Longest single step: the 2 600-step meta-train (~11 min, backgrounded while the UI was built in parallel).
