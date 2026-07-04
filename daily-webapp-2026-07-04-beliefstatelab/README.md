# BeliefStateLab — Computational Mechanics & the Belief Geometry of Transformers

> An interactive, zero-dependency laboratory for **computational mechanics** — the theory of how a predictor must represent the hidden state of the process it models — and its striking consequence for deep learning: a transformer trained on next-token prediction **grows the belief-state geometry of the data-generating process inside its residual stream**. Every model here **trains live in your browser** on a hand-written reverse-mode tensor-autodiff engine. No frameworks, no WebGL, no network calls.

This lab rebuilds, from scratch, the central result of *[**Transformers Represent Belief State Geometry in their Residual Stream**](https://arxiv.org/abs/2405.15943)* (Shai, Riechers, Marzen, Barnett, Hoogland — NeurIPS 2024) — a landmark of the Bay Area interpretability agenda now pursued at **Simplex**, **PIBBSS**, **Timaeus**, and **MATS**. It sits alongside singular learning theory as the emerging *scientific* theory of what neural networks actually compute.

**Live:** open `index.html` — that's the whole app.

---

## The idea in one paragraph

A stochastic process is produced by a hidden machine (an **ε-machine**): hidden states, an emission alphabet, and a transition tensor. You only ever see the emissions. To predict optimally you don't need the hidden state — you need your **belief** about it: a probability distribution over states, i.e. a point in the **simplex**. Every symbol you read triggers one exact Bayesian update, so the meta-dynamics of prediction is a walk of a belief point around the simplex — the **Mixed-State Presentation**. The closure of that walk is the process's **belief-state geometry**, which for the *Mess3* process is a **fractal**. The paper's discovery: a transformer trained only to predict the next token reconstructs this exact geometry — fractal and all — **linearly** in its residual stream. This lab lets you watch that happen.

---

## The six modules

A curriculum from the generating machine up to the neural result.

| # | Module | What you do | The result it reproduces |
|---|--------|-------------|--------------------------|
| 01 | **The Generator** | Inspect ε-machines (Mess3, RRXOR, Noisy-Cycle, Golden-Mean, Even), stream live emissions | Why 2-state machines can have infinite Markov order; emission stats can't reveal hidden structure |
| 02 | **Belief Updating** | Feed symbols and watch the belief point move through the simplex via exact Bayes | The belief is the *sufficient statistic* for optimal prediction; predictively-equivalent pasts = causal states |
| 03 | **Belief Geometry** | Render every reachable belief (chaos game + BFS) | The **Mess3 fractal** — uncountably many causal states as the attractor of the belief-update IFS |
| 04 | **Complexity** | Read off entropy rate, excess entropy, block-entropy curves | The exact information-theoretic floor `hμ` a model is racing toward, and the memory `E` the belief state must store |
| 05 | **Transformer Learns It** | **Train a real transformer live**, PCA its residual stream, color by true belief | The **belief geometry emerges in activations** — linear-probe R² > 0.9; the fractal reappears from noise |
| 06 | **Prediction Arena** | Race the ε-machine oracle vs the trained transformer vs bigram vs unigram | Only belief-tracking predictors reach the `hμ` floor — belief geometry *is* the mechanism of optimal prediction |

Modules 05 and 06 share one live transformer, so the "it learned the geometry → it predicts optimally" story is end-to-end on a single model you trained.

---

## Why it's more than a demo

Everything is **real, verified computation** — checked offline in a headless browser before shipping:

- **Mess3 is a genuine fractal.** The corrected Moore-HMM presentation (`T[e][i→j] = A[i→j]·B[j][e]`, sticky transition × noisy emission) makes the belief update a true history-dependent contraction: the chaos game fills **600–1500+ distinct belief cells** and BFS keeps discovering new causal states. (A rank-1 emission tensor — a tempting shortcut — collapses this to 3 points; the lab uses the correct coupling.)
- **The information theory is exact.** Block entropies `H(L)` are computed by enumerating word probabilities via matrix products `π·∏T[e]`; the entropy rate `hμ` is a converged Monte-Carlo estimate over the stationary belief measure. At the default Mess3 (`x=0.05, a=0.8`): `h(1)=1.585`, `hμ=1.26`, excess entropy `E≈0.47` bits.
- **The transformer really trains.** A live-trained model descends from ~1.85 bits toward the entropy-rate floor; its **held-out** cross-entropy (≈1.32 bits) correctly sits *above* both the exact optimal finite-context loss (1.28) and `hμ` (1.26) — as it must, since no predictor can beat the entropy rate.
- **The geometry is linearly decodable.** A least-squares probe recovers the true belief from the residual stream at **R² ≈ 0.95**, and a PCA of the residuals, colored by the *ground-truth* belief the model was never shown, reproduces the Module-03 fractal.

## The engine

A compact reverse-mode **tensor autodiff** written for this page:

- **~14 differentiable ops**: `matmul`, `add`, `addBias`, `mulRow`, `scale`, `relu`, `transpose`, causal `softmax`, row `layernorm`, `embedRows`/`posRows` (gather with scatter-backward), and a fused cross-entropy.
- **Adam** with bias correction; training uses gradient accumulation over minibatches, chunked across animation frames so the UI stays live.
- A tiny **transformer**: token+positional embeddings → N pre-norm blocks (single-head causal attention + MLP with residuals) → unembed. Configurable `d_model`, layers, and context length.
- **PCA** via power iteration + deflation; a ridge-regularized **linear probe** via normal equations.

```
Stack:  single index.html · vanilla JS · Canvas 2D · dark UI · 0 dependencies
Math:   exact HMM belief engine · block-entropy info theory · chaos-game + BFS fractals
Neural: hand-written autodiff · single-head transformer · live PCA + linear probe
```

## Run locally

It's a static file — just open it:

```bash
open index.html
# or
python3 -m http.server 8000   # then visit http://localhost:8000
```

## Background & credits

- Shai, Riechers, Marzen, Barnett, Hoogland — *Transformers Represent Belief State Geometry in their Residual Stream*, **NeurIPS 2024**. [arXiv:2405.15943](https://arxiv.org/abs/2405.15943)
- Crutchfield & Young — *Inferring Statistical Complexity* (ε-machines, causal states, computational mechanics).
- Marzen & Crutchfield — *Nearly Maximally Predictive Features and Their Dimensions* (the Mess3 process).

Built as a **daily webapp** — one self-contained, from-scratch interactive lab per day.
