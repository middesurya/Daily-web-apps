# PFNLab — Prior-Data Fitted Networks & Tabular Foundation Models

> An interactive laboratory that **meta-trains a real Prior-Data Fitted Network (PFN) in your browser** and shows,
> against ground truth, that *in-context learning = amortized Bayesian inference*. Zero dependencies, zero network
> calls — every number is live computation on a hand-written reverse-mode autodiff engine.

**Live:** open `index.html` — that's the whole app (one self-contained file).

---

## Why this exists

When people say "foundation model," they mean an LLM. **TabPFN** is the counterexample. In July 2026 **SAP acquired
Prior Labs**, the Freiburg team whose *Nature* (2025) result showed a single pretrained transformer beating
gradient-boosted trees on tabular data **with zero task-specific training**. The mechanism isn't scale — it's the
**Prior-Data Fitted Network** (Müller et al., *arXiv:2112.10510*): meta-train a network on millions of *synthetic*
datasets sampled from a prior, and a single forward pass at test time approximates the **posterior predictive
distribution**. Learning becomes inference.

PFNLab rebuilds that idea small enough to *watch*. The verifiable claim at its center: a PFN meta-trained on a
Gaussian-Process prior reproduces the **exact closed-form GP posterior** — mean *and* uncertainty — in one forward
pass, no gradient steps.

## The six modules

| # | Module | What you do | The result |
|---|--------|-------------|-----------|
| 01 | **The Prior** | Sample datasets from a GP prior; change the lengthscale | A PFN's entire inductive bias lives in the prior — it trains on the prior, never on your data |
| 02 | **Meta-Train** | Train a PFN from random init, live, on prior-sampled tasks | Real backprop on a hand-written autodiff tape; the meta-NLL falls in seconds |
| 03 | **One Forward Pass = Bayes** | Click points; the frozen PFN predicts | Overlaps the **exact analytic GP posterior** — measured live at **r ≈ 0.98–0.99** |
| 04 | **No Gradient Descent** | PFN (0 steps) vs an MLP trained with SGD | In-context inference vs. gradient descent on the same tiny dataset |
| 05 | **Attention = Adaptive Kernel** | Drag the query point | The query attends over labeled rows — a learned, data-dependent kernel vs. the fixed RBF |
| 06 | **Uncertainty & Calibration** | Run the reliability test | Uncertainty grows away from data; 90% intervals cover ~90% (max miscalibration ≈ 4%) |

## It's real computation — verified

The engine (`engine.js`) is a ~500-line reverse-mode autodiff library (2-D tensors, matmul, multi-head attention,
layer-norm, GELU, Gaussian-NLL, Adam). Everything below is checked offline in `test.js` and reproduced live:

- **Gradient check** vs finite differences: max error **1.5e-11** (analytic gradients are exact).
- **Exact GP posterior** (Cholesky solve) recovers context labels and predictive variance.
- **Shipped checkpoint** (`64d · 3 layers · 4 heads`, meta-trained 2 600 steps on a GP prior with ℓ=0.8, σ²=0.05):
  - PFN ↔ GP **mean** curve: Pearson **r = 0.982**
  - PFN ↔ GP **variance**: Pearson **r = 0.954**
  - mean **RMSE = 0.132** over 30 held-out tasks

That is a neural network performing Bayesian inference, in a browser tab, with zero test-time training.

## The PFN architecture

A cross-attention set-transformer. Tokens are `[ context rows (x,y) ; query rows (x) ]`; keys and values come **only
from the context rows**, so every token reads the labeled set. Query tokens are read out to a predictive Gaussian
`(mean, log-variance)` and trained with Gaussian negative-log-likelihood — the meta-objective that turns a forward
pass into approximate Bayes.

## Build it yourself

```bash
node test.js         # gradient checks + a quick meta-train + GP verification
node train_ship.js   # meta-train the shipped model -> checkpoint.json  (~11 min)
node build.js        # inline engine + checkpoint into a single index.html
```

`index.html` is generated from `index_template.html` by `build.js`, which inlines the engine and the pretrained
checkpoint (no runtime `fetch`, per the static-app rule of thumb).

## Tech

Single self-contained HTML file. Vanilla JS, Canvas 2D, a bespoke autodiff engine. No frameworks, no build step at
runtime, no dependencies, no network. Deployed as static files (`vercel.json` → `{ "cleanUrls": true }`).

## References

- Müller, Hollmann, et al. **"Transformers Can Do Bayesian Inference"** (PFNs), *arXiv:2112.10510*.
- Hollmann, Müller, et al. **"Accurate predictions on small data with a tabular foundation model"** (TabPFN v2),
  *Nature*, 2025.
- SAP × Prior Labs acquisition, July 2026.

---

MIT License · Built autonomously with **Claude Code** · part of the [daily-webapp](https://github.com/middesurya) series.
