# DiffuScript — Discrete Diffusion Language Model Laboratory

> A real **diffusion language model** that trains live in your browser and generates text by *denoising a sequence of masks*, not by predicting one token at a time. Zero dependencies, zero network calls — a hand-written tensor-autodiff engine, a bidirectional transformer, and the full masked-diffusion train/sample loop, all in one `index.html`.

In 2025 a new class of language model reached production: **diffusion LLMs**. Inception Labs' **Mercury** generates 1,100+ tokens/sec, Google's **Gemini Diffusion** (announced at I/O 2025) hits ~1,500 tok/s, and the open **LLaDA‑8B** (Nie et al., 2025) showed a non‑autoregressive model can match autoregressive ones on standard benchmarks. Instead of writing left‑to‑right, these models start from all‑`[MASK]` and **refine the whole sequence in parallel**.

DiffuScript rebuilds that idea at a scale small enough to *watch every token emerge from noise* — and rigorous enough to reproduce the field's central, non‑obvious result: **why diffusion LLMs are bootstrapped from autoregressive checkpoints.**

**Live:** open `index.html`. That's the whole app.

---

## The six modules

A curriculum from the forward noising process up to the 2026 production recipe. Modules 3–6 reuse the diffusion model you train in Module 2.

| # | Module | What you do | The idea it makes concrete |
|---|--------|-------------|----------------------------|
| 01 | **Forward process** | Drag time `t`; watch a sentence dissolve into `[MASK]` | Absorbing‑state (masked) discrete diffusion — the text analogue of Gaussian noising |
| 02 | **Train the denoiser** | Train a bidirectional transformer with the MDLM/LLaDA loss; watch loss & masked‑token accuracy climb live | The reverse process is one network `p_θ(x₀ \| x_t)` predicting masked tokens |
| 03 | **Generation** | Sample from all‑`[MASK]`; watch the denoising **trajectory** build row‑by‑row | LLaDA confidence‑based parallel decoding; the **NFE** (steps) ↔ quality trade |
| 04 | **The coordination tax** | Measure slot‑validity vs. subject–verb **agreement** across order/steps/temperature | Why parallel decoding breaks token dependencies — the quality–speed frontier |
| 05 | **Any‑order infilling** | Pin any tokens, generate the rest (incl. middle‑fill) | The capability autoregressive models structurally **cannot** do |
| 06 | **AR vs. Diffusion** | Train both on identical data; then **initialise diffusion from the AR weights** and fine‑tune | The 2026 recipe behind LLaDA/Mercury/Gemini Diffusion |

---

## The corpus — a grammar with one long-range rule

Every sentence is exactly 8 tokens:

```
[Det] [Adj] [Noun:subject] [Verb] [Det] [Adj] [Noun:object] [.]
```

Two subject kinds — **animals** (cat, dog, bird, fox, panda) and **agents** (robot, child, engineer) — and the **verb must agree** with the subject's kind (animals *chase/watch/follow/see*; agents *like/find/build/read*). That agreement spans positions 2→3: a **non‑local dependency**, and exactly the thing parallel decoding struggles to coordinate. Part‑of‑speech slot‑validity is easy; **agreement is the microscope** for everything interesting about diffusion LMs.

---

## The headline result (reproducible in Module 06)

Train an autoregressive model and a diffusion model on the *same* data with the *same* architecture, then measure how often each respects the agreement rule. In our offline reference runs (your live numbers will vary by seed and training budget):

| Model (identical data & architecture) | Slot validity | **Subject–verb agreement** | Generation |
|---|:--:|:--:|:--:|
| **Autoregressive** | ~100% | **~100%** | 8 sequential passes |
| **Diffusion — from scratch** | ~100% | **~31% (≈ chance)** | few parallel passes |
| **Diffusion — AR‑initialised → fine‑tuned** | ~100% | **~78%** | few parallel passes |

The from‑scratch masked model learns the slot structure perfectly but **cannot reliably learn the agreement** — when sampling in parallel it commits the verb before the subject is resolved, and even with the subject visible its conditional stays soft. The autoregressive model gets agreement *for free* because it always reads the subject before writing the verb. **Bootstrapping the diffusion model from the AR checkpoint transfers the dependency** while keeping parallel, any‑order generation.

This is not a toy artifact — it is precisely why, as of early 2026, the dominant recipe is to *initialise from a pre‑trained AR model and continue training with the diffusion objective.* DiffuScript lets you reproduce that finding from scratch in under two minutes.

---

## Why it's more than a demo — verified before shipping

The engine ships with an offline test suite (`/test`, not part of the app):

- **Gradient checks** on all 12 differentiable ops via central finite differences — max relative error **~1e‑9**.
- **Masked‑diffusion training** provably reduces loss and the **LLaDA confidence sampler reconstructs structured sequences at 100%** from all‑`[MASK]`.
- The **temperature trade‑off** and **AR‑init recovery** curves above were measured over hundreds of samples per setting.
- A **jsdom end‑to‑end pass** drives all six modules' real UI and asserts zero runtime errors.

Every number you see in the app is computed live, in your browser, from these same primitives.

## The engine

A compact reverse‑mode **tensor autodiff** written for this page:

- **12 differentiable ops**: `matmul`, `addBias`, `add`, `scale`, `gelu`, `RMSNorm`, `transpose`, masked‑aware row `softmax`, `gather` (embeddings), column `slice`/`concat` (multi‑head), and a fused masked cross‑entropy.
- A **transformer** that runs **bidirectional** (diffusion) or **causal** (autoregressive) from the same code — the only difference is the attention mask. This makes the AR→diffusion weight transfer in Module 06 a literal `data.set(...)`.
- **Adam** with bias correction; the **MDLM/LLaDA** objective (`1/t`‑weighted cross‑entropy on masked positions); and LLaDA‑style samplers (low‑confidence, random, and semi‑autoregressive **block** decoding).
- Training is **chunked across animation frames**, so the page stays responsive while models learn.

```
Stack:   single index.html · vanilla JS · Canvas 2D · dark UI · 0 dependencies
Models:  bidirectional masked-diffusion transformer · causal AR transformer (shared code)
Loss:    MDLM / LLaDA  (1/t-weighted masked cross-entropy)
Sampling: confidence-based · random · semi-autoregressive block (LLaDA)
```

## Background & references

- **LLaDA** — *Large Language Diffusion Models*, Nie et al., 2025 (masked diffusion at 8B; low‑confidence & semi‑autoregressive remasking).
- **MDLM / SEDD** — simplified masked diffusion and score‑entropy discrete diffusion (the principled objectives for absorbing‑state text diffusion).
- **Mercury** — Inception Labs, 2025 (first commercial diffusion LLM; block diffusion in production).
- **Gemini Diffusion** — Google DeepMind, Google I/O 2025.

Built 2026‑06‑07 as part of the *daily web app* series. No frameworks were harmed.
