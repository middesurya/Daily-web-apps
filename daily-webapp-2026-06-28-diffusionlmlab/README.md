# DiffusionLM Lab — train a diffusion language model in your browser

> Language models that **don't** predict the next token. Train a real **masked discrete diffusion language model** live in your browser on a hand-written tensor-autodiff engine, then watch it write sentences by *denoising* — filling a blank canvas of `[MASK]` tokens in parallel, in any order. No frameworks, no WebGL, no network calls.

**Live:** open `index.html` — that's the whole app, one file, zero dependencies.

---

## Why this, why now

Every GPT-style model writes text one token at a time, left to right. In 2025–26 a different paradigm broke out of the labs and into shipped products — **diffusion language models** — and "is next-token prediction dead?" became one of the loudest architecture arguments on AI/X:

- **Mercury** (Inception Labs — a Bay-Area / Stanford spinout from Stefano Ermon's group) shipped the first commercial diffusion LLM at **1,000+ tokens/sec** on an H100, 5–10× faster than comparable autoregressive models.
- **Gemini Diffusion** (Google DeepMind) reached ~1,480 tok/s while matching its autoregressive sibling on coding benchmarks.
- **LLaDA** proved the recipe scales — the first 8B-parameter diffusion LM trained from scratch.

This lab rebuilds the core ideas from scratch — small enough that the *mechanism* stays legible — and lets you run the thing the argument is actually about.

---

## The five experiments

| # | Module | What you do | The idea it makes concrete |
|---|--------|-------------|----------------------------|
| 01 | **The Forward Process** | Drag the noise level `t` and watch a sentence dissolve into `[MASK]` | Discrete diffusion = progressive masking toward an absorbing state; `E[masked] = t` |
| 02 | **Train the Diffusion LM** | Live training on the masked-denoising objective | Predict masked tokens from *both-sided* context; loss falls, the grammar rules emerge (verified to 100%) |
| 03 | **Iterative Denoising** | Generate from an all-`[MASK]` canvas with Mask-Predict | Tokens crystallize in parallel, in any order; re-masking corrects early mistakes; the speed↔quality frontier |
| 04 | **Diffusion vs Autoregressive** | Train a GPT-style baseline on the same data and race them | Forward passes, generation order, and what each paradigm structurally can / can't do |
| 05 | **Infilling & Editing** | Mask arbitrary words and let the model fill them | Bidirectional infilling from context on *both* sides — the diffusion superpower, the autoregressive blind spot |

Experiments 03 and 05 reuse the model you train in **02**, so start there.

---

## The toy world: "Predator–Prey" grammar

To keep the model small enough to understand, it learns a tiny formal language of 9-word sentences over a 23-token vocabulary, with **genuine long-range structure** so generation isn't trivial:

```
the  <size>  <animal>  <verb>  <prep>  the  <size>  <animal>  .
```

- **Rule 1 — agreement:** the verb matches the *subject's* class. Predators (fox, cat, hawk, wolf) `chase`/`hunt`; prey (mouse, hare, finch, deer) `flee`/`hide`.
- **Rule 2 — opposition:** the object animal is the *opposite* class of the subject.

These rules couple words up to 5 positions apart — which is exactly why a *bidirectional* model that sees both ends before committing the middle is more than a parlor trick. A built-in validity checker measures how often generations obey the full grammar.

---

## The engine

Everything runs on a ~150-line reverse-mode **tensor autodiff** engine written for this page and verified offline against finite-difference gradients:

- **Ops:** matmul, transpose, add, row-broadcast bias, scale, ReLU, **RMSNorm**, row-softmax (with optional causal mask), token+positional embedding, masked cross-entropy.
- **Model:** a tiny **bidirectional** transformer — 2 layers, `d_model` 64, single-head attention, RMSNorm, pre-norm residual MLP. The autoregressive baseline is the *same* code with a causal mask and a next-token objective.
- **Optimizer:** Adam with warmup + cosine-decayed learning rate and gradient clipping.
- **Sampler:** **Mask-Predict (CMLM)** — each pass re-predicts the masked positions, keeps the most-confident, and re-masks the rest, so early mistakes can be corrected.

### What's real, and what's hard (an honest note)

This is genuine computation, not a canned demo:

- The model learns both grammar rules — verified by masking a slot and checking the prediction's class (the in-app **Test grammar rules** button; ~100% when trained).
- **Infilling is reliable.** With context on both sides pinning the answer, the model fills masked spans correctly and consistently — including inferring a masked *subject* from the verb and object to its right, which an autoregressive model has no mechanism to do.
- **Unconditional generation from pure noise is the genuinely hard regime** — and the lab says so. Bootstrapping several coupled words from an empty canvas can produce grammar errors, because once two tokens are committed inconsistently the intermediate sequence is off the training distribution. This is a real property of masked-diffusion decoding, not a rough edge — and it's exactly why deployed diffusion LMs shine at *conditional* generation (infilling, editing, code), which experiment 05 makes tangible.

Because models are tiny and train live, expect a little run-to-run variance — that's part of the point. Train one, measure it, reset and train another.

---

*Built as a daily web app. Single file, no dependencies, no build step, no network.*
