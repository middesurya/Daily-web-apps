# Daily Webapp — build memory

Running notes for the autonomous daily-webapp builder. **Read this before picking a topic** so new builds don't
repeat existing ones. The portfolio lives at github.com/middesurya.

## Hard rule: check the profile first, avoid near-duplicates

The portfolio is **heavily saturated with in-browser "train-a-model" ML/physics Labs**. Before building, list
`user:middesurya` repos and make sure the topic is genuinely new. Topics already covered (do NOT repeat):

- **Mechanistic interpretability** — covered 3×: MechInterpLab, superposition-lab, circuittracelab. Off-limits.
- **Grokking** — 2× (groklab, grokscope). **Optimizers** — muonlab. **Quantization** — bitnetlab.
- Reasoning/test-time: latentreasonlab, reasonforge, tttlab, ctmlab, tinyrecurselab.
- Generative: difflmlab, meanflowlab, flowmatchlab, ebtlab, gaussiansplatlab. Architectures: mambalab, moe-lab,
  hopfieldlab, specdecode-lab. Alignment: alignlab. World models: worldmodellab.
- Lots of math/physics theory labs (hyperbolic, tropical, geometric algebra, renorm, koopman, info-geometry,
  conformal, causal, QEC, topology, free-energy/active-inference, PINN, symbolic regression, KAN, VSA, …).

## What "innovative / narrower niche / out-of-the-box" has meant that worked

- Pick a topic **absent** from the list, ideally tied to a **current** X / Bay-Area / HN trend.
- Prefer a claim with a **closed-form ground truth** so the app can *verify* itself live (much stronger than a demo).
- Keep the "real computation in the browser, zero deps" bar — it's what makes these solid.

## Builds

| Date | Name | Topic | Note |
|------|------|-------|------|
| 2026-07-25 | **pfnlab** | Prior-Data Fitted Networks / tabular foundation models (TabPFN) | Meta-trains a real PFN; verified vs exact GP posterior (mean r=0.98). Trend: SAP × Prior Labs, Jul 2026. |

## Technical patterns that work

1. **Never `fetch()` data in a static HTML app** — inline it. Ship model checkpoints by injecting JSON into the HTML
   at build time (`build.js` replaces a placeholder), not via a runtime request.
2. **Validate every inline `<script>`** in the build step with `new Function(src)`; dead code with a syntax error
   silently breaks the whole page. Remove unused code before shipping.
3. Hand-written reverse-mode autodiff in JS is fast enough to **meta-train small transformers live** (browser) and to
   ship a stronger **pretrained checkpoint** trained offline with Node.
4. For uncertainty models, the **variance head needs more capacity/steps** than the mean to calibrate.
5. `vercel.json` for static multi-file apps: just `{ "cleanUrls": true }`. No catch-all rewrites.
6. Verify in the pre-installed Chromium via Playwright (`executablePath` under `/opt/pw-browsers`); assert **0
   console errors** and check that key live metrics land in range.
