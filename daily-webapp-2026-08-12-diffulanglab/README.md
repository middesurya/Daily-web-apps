# DiffuLangLab — Masked-Diffusion Language Models, From Scratch

> An interactive, zero-dependency laboratory for **diffusion language models** — the
> non-autoregressive paradigm that generates text by iteratively *unmasking* tokens in
> parallel instead of predicting one token at a time. A real masked-diffusion LM
> **trains live in your browser** on a hand-written Float64 tensor-autodiff engine.
> No frameworks, no WebGL, no TensorFlow.js, no network calls.

Diffusion LLMs went from research curiosity to shipping product in 2025–2026: **Inception
Labs' Mercury** (the first commercial-scale dLLM, and **Mercury 2** — the first
reasoning-capable one — in Feb 2026), **Google DeepMind's Gemini Diffusion** (~1,500
tok/s), and the open **LLaDA** line (800+ tok/s, ~150k monthly downloads). They all
replace left-to-right generation with a **denoising** process. This lab rebuilds that
idea from first principles, small enough that the *mechanism* stays legible and every
number is something you watched the model learn.

**Live:** open `index.html` — that's the whole app (single 78 KB file, 0 dependencies).

---

## The six modules

A curriculum: each module builds on the last, from training the model to the variational
bound that justifies it.

| # | Module | What you do | The idea it makes concrete |
|---|--------|-------------|----------------------------|
| 01 | **Trainer** | Train a real bidirectional masked-diffusion transformer on a ring grammar | The `1/t`-weighted masked cross-entropy (the MDLM/LLaDA NELBO); watch the learned transition matrix snap onto the truth |
| 02 | **Forward Corruption** | Drag time `t`, compare noise schedules | The *absorbing-state* forward process — text dissolving into `[MASK]` — that generation runs in reverse |
| 03 | **Generation Theater** | Generate from all-`[MASK]`, scrub the denoising steps | **Confidence remasking** (MaskGIT/LLaDA): many tokens committed per step ⇒ K steps, not one-per-token |
| 04 | **AR vs Diffusion Arena** | Train an autoregressive baseline, race them | Same net + data + params; diffusion trades a causal mask for **any-order, fewer-NFE** generation |
| 05 | **Any-Order Infilling** | Pin any subset of positions, fill the rest | **Bidirectional conditioning** — the thing an autoregressive model physically cannot do |
| 06 | **The ELBO & Schedules** | Read the objective, tweak schedules | Why masked prediction *is* a generative likelihood bound; three equivalent readings of one model |

Modules 03–05 all reuse the diffusion model you train in **01**; module 04 additionally
trains a causal (autoregressive) twin so the comparison is apples-to-apples.

---

## Why it's more than a demo

Everything is **real computation**, verified offline before shipping.

- **A hand-written reverse-mode autodiff engine** (Float64) implements matmul, bias,
  LayerNorm, row-softmax, bidirectional/causal attention, embedding lookup, and a fused
  masked cross-entropy — each with an analytic backward pass.
- **18 / 18 finite-difference gradient checks pass** (max relative error ~1e-8), covering
  every primitive *and* the full transformer end-to-end. Run them yourself:
  ```bash
  cd verify && node test.js
  ```
- **The model genuinely learns.** On the ring grammar (`A→B→C→D→E→A` with noise), ~700
  training steps (~25–40 s) reach:
  - masked-token reconstruction **≈ 70–74 %** at 30–50 % masking,
  - a learned transition matrix whose argmax **exactly matches** the ground-truth ring
    (verifiable: `learned argmax-next` == `true argmax-next` in `verify/test.js`),
  - generated-sequence **bigram KL on the order of 0.1–0.2** vs the true chain (it drops
    further at lower sampling temperature).
- **The arena is a fair fight.** Same architecture and parameter count; the only
  difference is the attention mask and the objective. Typical in-app result: the diffusion
  model reaches a **lower bigram KL than the AR baseline** (e.g. ~0.07 vs ~0.24) using
  **8 forward passes vs the AR model's 15** — while also being the only one that can infill
  from both sides. (The AR twin produces more rigidly-forward walks — higher per-step
  grammar validity but *worse* distributional fidelity, because it under-samples the
  grammar's rarer transitions.)

These are the actual primitives dLLM researchers use — the absorbing-diffusion NELBO,
confidence-based parallel decoding, any-order factorization — shrunk to a scale you can
watch train in seconds.

---

## The engine

A compact but honest transformer, all in `index.html`:

- **Model:** token + learned-positional embeddings → *N* pre-LN transformer blocks
  (bidirectional self-attention + MLP) → LayerNorm → linear head over the vocabulary.
  `[MASK]` is a dedicated extra embedding row.
- **Objective (masked diffusion / LLaDA):**

  &nbsp;&nbsp;`L(θ) = E_{t~U(0,1)} E_{x₀,xₜ} [ (1/t) · Σ_{i: xₜ(i)=[MASK]} −log pθ(x₀(i) | xₜ) ]`

  Mask each token i.i.d. with probability `t`, reconstruct the originals, weight by `1/t`
  (this weight is *derived*, not tuned: for the linear schedule `αₜ=1−t`, the continuous-time
  bound gives `α′ₜ/(1−αₜ) = 1/t`).
- **Optimizer:** Adam with global grad-norm clipping (the `1/t` weight is high-variance).
- **Generation:** start all-`[MASK]`; each round predict every masked position, keep the
  most-confident, remask the rest; K rounds ⇒ K forward passes. Supports temperature,
  random vs confidence remasking, and clamped positions for infilling.
- **AR baseline:** the same class with a causal attention mask and next-token loss;
  generates strictly left-to-right.

## References

- **LLaDA** — Nie et al., *Large Language Diffusion Models*, [arXiv:2502.09992](https://arxiv.org/abs/2502.09992)
- **MDLM** — Sahoo et al., *Simple and Effective Masked Diffusion Language Models*, [arXiv:2406.07524](https://arxiv.org/abs/2406.07524)
- **SEDD** — Lou et al., *Discrete Diffusion Modeling by Estimating the Ratios of the Data Distribution*, [arXiv:2310.16834](https://arxiv.org/abs/2310.16834)
- **MaskGIT** — Chang et al., *Masked Generative Image Transformer*, [arXiv:2202.04200](https://arxiv.org/abs/2202.04200)
- **Mercury** — Inception Labs, [commercial-scale diffusion LLM](https://www.inceptionlabs.ai/blog/introducing-mercury)

---

## Run locally

It's a single static file — open `index.html`, or serve the folder:

```bash
npx serve .        # or: python3 -m http.server
```

Reproduce the gradient checks and the convergence run:

```bash
cd verify && node test.js
```

## License

MIT © 2026. Built autonomously with [Claude Code](https://claude.com/claude-code) as a
daily webapp. Part of the [daily-webapp](https://github.com/middesurya?tab=repositories&q=daily-webapp)
series.
