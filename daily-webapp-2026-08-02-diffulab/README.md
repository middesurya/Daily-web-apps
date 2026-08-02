# DiffuLab — watch a language model think in parallel

> A zero-dependency lab where a **real masked diffusion language model** trains in your browser and **denoises whole sentences in parallel** — not left to right. Every gradient comes from a hand-written reverse-mode autodiff engine. No frameworks, no WebGL, no network calls.

**Live:** open `index.html`. **Repo:** [github.com/middesurya](https://github.com/middesurya)

Diffusion language models were the breakout architecture of 2025–26 — Inception Labs' **Mercury**, Google DeepMind's **Gemini Diffusion**, and **LLaDA** (Nie et al.) all generate text by *denoising a field of `[MASK]`s in parallel* instead of predicting one token at a time. This lab rebuilds that idea from scratch, small enough that you can watch every step of the reverse process resolve on screen.

---

## What you can do

| Section | What happens |
|---|---|
| **Denoising Theater** | Press play and watch an all-`[MASK]` sequence resolve into a correct arithmetic sentence — **out of order**, most-confident-first. The confidence bars are the model's actual probability mass on each pick. |
| **Constraint Lab** | Click cells to **clamp** them, leave the rest masked, generate. Fix the *answer* and the model **invents operands that satisfy it**; fix the operands and it **computes**. Same weights, run backwards and forwards — because attention is bidirectional. |
| **Temperature Explorer** | Sweep the sampling temperature and plot the **accuracy-vs-diversity frontier**: low temp → nearly every sentence is arithmetically correct but they repeat; high temp → wild variety, more mistakes. |
| **Live Training** | Reset the weights to noise and watch the same autodiff engine relearn arithmetic from the masked-diffusion loss, live, on your CPU. |

---

## Why it's more than a demo

Everything is **real computation**, verified offline before shipping:

- The **autodiff** was gradient-checked against finite differences on the full attention→MLP→LayerNorm→cross-entropy pipeline: max relative error **≈ 1.8e-8**.
- The **training data** is the *complete* set of one-digit additions and non-negative subtractions rendered as English words. "Learning arithmetic" means learning the *relation* `C = A ± B`, then deploying it in whatever direction the masks demand.
- After ~2,600 steps the model reaches **~97% arithmetic validity** on unconditional generation while producing **130+ distinct** sentences — it generalizes the relation, it isn't memorizing one answer.
- Constraint-conditioned infilling (fix the result, infer the operands) satisfies the constraint **~95%** of the time.

These are the actual primitives behind commercial diffusion LLMs — shrunk to a scale you can hold in your head and watch train in a couple of minutes.

---

## How masked diffusion language models work

**Forward process (corruption).** Text is discrete, so instead of Gaussian noise we use an *absorbing state*: as time `t` goes 0→1, each token is independently replaced by `[MASK]` with growing probability. At `t=1` the sequence is pure mask; at `t=0` it's clean data.

**Training objective.** Given a partially masked sequence, predict the original tokens at the masked slots (cross-entropy), with the loss weighted by `1/t`. Integrated over all noise levels this is a valid **evidence lower bound** on the data likelihood (MDLM, Sahoo et al. 2024; LLaDA, Nie et al. 2025).

**Bidirectional attention.** Unlike an autoregressive model that factorizes `p(x)=∏ p(xᵢ|x<ᵢ)`, a diffusion LM uses *full* attention — every prediction conditions on all currently-known tokens, past **and** future. That's why infilling and generation are the same operation, and why decoding can be **parallel** (the source of Mercury/Gemini Diffusion's throughput).

**Generation (reverse process).** Start from all `[MASK]`. Run the model, sample a token for every masked slot, **freeze the most confident ones**, leave the rest masked, and repeat. Coarse-to-fine: the model plants the words it's surest about and lets the rest crystallize around them (LLaDA's low-confidence remasking sampler).

---

## The engine

A **2-layer, 4-head transformer** (`d=64`, GELU MLPs, pre-LayerNorm, learned token + positional embeddings) — about **70,000 parameters**. The tensor library, reverse-mode autodiff, Adam, the diffusion loss, and the confidence sampler are ~500 lines of dependency-free JavaScript that run **identically in Node** (where the gradients were unit-tested) and in your browser.

- `index.html` — UI + the full inline engine (`window.DiffuLab`).
- `app.js` — the interactive controllers (theater, constraint lab, sweeps, live training).
- Pretrained weights are embedded inline (Float32, base64) so the app works instantly; "Train from scratch" resets to noise and relearns live.

## Tech

Vanilla HTML/CSS/JS. No build step, no dependencies. Deploys as a static site.

## References

- **LLaDA — Large Language Diffusion Models**, Nie et al., 2025 — [arXiv:2502.09992](https://arxiv.org/abs/2502.09992)
- **MDLM — Simple and Effective Masked Diffusion Language Models**, Sahoo et al., 2024 — [arXiv:2406.07524](https://arxiv.org/abs/2406.07524)
- **Inception Labs — Mercury**, the first commercial diffusion LLM — [inceptionlabs.ai](https://www.inceptionlabs.ai/)
- **Google DeepMind — Gemini Diffusion** — [deepmind.google](https://deepmind.google/models/gemini-diffusion/)

## License

MIT © 2026 Surya Midde
