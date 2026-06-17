# DiffuseLM Lab — Diffusion Language Models Laboratory

> An interactive, zero-dependency laboratory for **diffusion language models** (dLLMs) — the masked / absorbing-state discrete diffusion paradigm behind Inception Labs' **Mercury** and the open **LLaDA** family. A real bidirectional transformer denoiser **trains live in your browser** on a hand-written tensor-autodiff engine, then generates text by **parallel iterative un-masking** instead of left-to-right next-token prediction. No frameworks, no WebGL, no network calls.

In February 2026, Inception Labs' **Mercury 2** became the first reasoning-capable diffusion LLM and hit **1000+ tokens/second** on an H100 — 5–10× faster than comparable autoregressive models — by generating tokens *in parallel* and refining them over a handful of denoising steps. Open models like **LLaDA 2.x** reach ~800 tok/s. Diffusion language modeling has gone from research curiosity to deployed product, and it is one of the most-discussed shifts in the field. This lab rebuilds the whole idea from scratch, small enough that you can watch every token snap into place.

**Live:** open `index.html` — that's the whole app.

---

## The six modules

The lab is a curriculum. Modules **03–06 use the denoiser you train in 02**, so the whole story is end-to-end on one model you trained yourself.

| # | Module | What you do | The idea it reproduces |
|---|--------|-------------|------------------------|
| 01 | **Forward Corruption** | Slide the noise level `t` from 0→1 and watch a sentence dissolve into `▒` | The absorbing-state forward process; `q(xₜ|x₀)` factorizes over positions |
| 02 | **Train the Denoiser** | Train a 2-layer bidirectional transformer to predict masked tokens at random noise levels | The masked-diffusion objective (LLaDA / absorbing-state D3PM): cross-entropy on masked positions only |
| 03 | **Parallel Decoding** | Generate from pure mask; watch the un-masking trajectory grid fill in | Progressive confidence un-masking (the MaskGIT / LLaDA decoder); `T` = the speed↔quality dial |
| 04 | **AR vs Diffusion** | Race left-to-right decoding against parallel decoding; infill a gap | NFE economics + the **bidirectional advantage**: conditioning on the *future* |
| 05 | **Speed–Quality** | Sweep the number of steps and plot grammaticality vs forward passes | The dLLM **Pareto frontier**; confidence order beats random beats left-to-right |
| 06 | **Guided Infilling** | Lock any tokens to words you choose; let diffusion fill the rest | Controllable / constrained generation and infilling without retraining |

---

## Why it's more than a demo

Everything is **real computation**, verified offline before shipping.

- **The engine** is a hand-written reverse-mode autodiff over dense `Float64` tensors: `matmul`, `LayerNorm`, full (bidirectional) self-attention, GELU, and a masked cross-entropy — each with a manually derived backward pass. Adam optimizer. ~72k parameters.
- **The denoiser** is trained on the masked-diffusion objective: each step samples a fresh noise level `t∈(0,1)`, masks tokens independently with probability `t`, and is scored only on reconstructing the masked positions. It learns to denoise at *every* corruption level at once.
- **The decoder** is genuine progressive-confidence un-masking: predict all masked slots, commit (freeze) the most confident ones, repeat. Watching the model commit the structural words first (`the`, `.`) and content words later — as bidirectional context accrues — is the whole mechanism made visible.

### The toy language is the point

The training data is a small combinatorial grammar with real **agreement constraints**: adjectives must agree with their noun's class (`big/red/blue/lazy` for `cat/dog/fox/elk`; `small/fast/wise/calm` for `owl/bee/ant/hen`), and the verb must agree with whether the subject is a predator. These cross-token dependencies are what make the **number of denoising steps actually matter**: decode everything in one parallel shot and the model often violates agreement (it commits the adjective without having seen the noun); give it more steps and later commits condition on earlier ones, so grammaticality climbs. That upward Pareto curve — measured live in module 05 — is exactly the curve dLLM research lives on, shrunk to a scale you can watch.

Verified before shipping (~1200–1500 training steps, ≈1–2 minutes in-browser):

- Loss falls from ~3.6 to ~1.3 nats; generations turn from noise into clean sentences such as *"the blue dog slowly finds the small bee beside the small cat ."* with correct adjective–noun and subject–verb agreement.
- **Grammaticality rises with steps**: confidence-order decoding climbs steeply as `T` grows from 1 to 13 forward passes, while random order lags and left-to-right needs the full budget to catch up — precisely why autoregression has no parallel shortcut.
- **Infilling respects both sides**: lock the two nouns and the adjectives adapt to agree; lock a prefix *and* a suffix and the masked middle is filled consistently with the future — something a causal model cannot do.

## The model

A `width-64`, 2-layer, single-head **bidirectional** transformer with learned token + position embeddings, pre-LayerNorm residual blocks, and a tied-free output head over a 37-token vocabulary (13-token sentences). Everything runs on the CPU in pure JavaScript; training a usable denoiser takes ~1–2 minutes and you can watch it happen.

---

Built for the **daily-webapp** series · 2026-06-17 · pure-JS autodiff, zero dependencies.
