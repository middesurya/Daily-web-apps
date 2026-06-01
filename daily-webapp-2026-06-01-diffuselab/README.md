# DiffuseLab — Diffusion Language Models, trained live in your browser

> An interactive, zero-dependency laboratory for **diffusion language models** — the non-autoregressive paradigm behind **LLaDA**, Inception's **Mercury**, and **Gemini Diffusion**. A tiny transformer **trains live in your browser** on a hand-written reverse-mode autodiff engine, then generates text by **parallel denoising**. No frameworks, no WebGL, no network calls.

Through 2025–26, diffusion LLMs went from a research curiosity to a genuine challenger of autoregression: LLaDA showed an 8B masked-diffusion model can match LLaMA-3-class autoregressive models, and Inception's Mercury hit **1000+ tokens/second** by refining text in parallel instead of one token at a time. DiffuseLab rebuilds that machinery from scratch — small enough that every mechanism stays legible and every claim is exactly measurable.

**Live:** open `index.html` — that's the entire app.

---

## What you can do

The lab is five connected modules. Modules ③–⑤ use the model you train in ②.

| # | Module | What you do | What it shows |
|---|--------|-------------|---------------|
| — | **Overview** | — | Autoregressive (sequential, left→right) vs. diffusion (parallel denoising) generation, side by side |
| ① | **The forward process** | Drag the corruption level *t* | Absorbing-state discrete diffusion: each token flips to `[MASK]` with prob *t*; at *t*=1 the sentence is pure noise |
| ② | **Train the denoiser** | Set hyper-parameters, press train | A 2-layer transformer learns the masked-diffusion objective **live** — watch the loss fall and an infiller emerge. An identical-capacity autoregressive model trains alongside for comparison |
| ③ | **The reverse process** | Generate from all-`[MASK]` | Confidence-based parallel denoising (the Mercury trick): commit the most-certain tokens each step, watch a globally-consistent sentence self-assemble from noise |
| ④ | **Any-order infilling** | Hide any pattern of tokens | **The reversal curse.** The diffusion model infills from *any* direction; the autoregressive model collapses to chance the instant the answer lies to the *left* of its evidence |
| ⑤ | **Steps ↔ quality** | Sweep the number of denoising steps *T* | The speed/quality dial: where accuracy saturates is the free lunch that makes diffusion LLMs fast |

---

## The headline result: the reversal curse

Modules ② and ④ together make a clean, exactly-measurable point. Both models are trained on the same data with the same parameter count. Going **forward** (predict the echo from the source) they are both near-perfect. Going **backward**, they diverge completely:

| hide pattern | inference direction | diffusion | autoregressive |
|---|---|---|---|
| hide echo | forward (source → echo) | ~100% | ~100% |
| hide source | backward (echo → source) | ~100% | ≈ chance |
| hide both ends | inward | ~100% | ~50% |
| checkerboard | scattered | ~95%+ | ~50% |

An autoregressive model factorises `p(x) = ∏ p(xₜ | x₍<ₜ₎)` — it is *structurally* unable to condition on the future, so it cannot fill a blank from the text that follows it. A diffusion model models the whole sequence bidirectionally and infills in any order. This is exactly why diffusion LMs are compelling for **infilling, editing, and code completion**.

---

## It is real computation, verified offline

Everything trains and runs in the browser on a from-scratch tensor engine — there are no pre-baked weights and no API calls.

- **Reverse-mode autodiff** over 2-D tensors: `matmul`, `add`, bias-add, `gelu`, `softmax`, `layernorm`, `transpose`, column slice/concat, causal mask, cross-entropy. Every op was **gradient-checked** against central differences to float-precision before shipping.
- **The transformer** is a real multi-head, multi-layer encoder with learned token + positional embeddings, pre-computed Adam state, warmup + cosine LR schedule.
- **The masked-diffusion objective** is the LLaDA-style training signal (sample a corruption level, mask, predict the originals).
- **The sampler** is confidence-based parallel denoising with optional temperature and three commit strategies (confidence / random / left→right).

### A note on what made it train

A tiny transformer under *purely random* masking collapses to predicting the marginal — the "which neighbour do I attend to?" signal is too inconsistent for a 2-layer model to escape the lazy solution. DiffuseLab uses a small **curriculum**: warm up on clean whole-half masking to establish bidirectional attention routing, then blend in random masking so the model also learns to generate from scratch. Offline this reaches ~100% on every infill direction **and** 100%-valid generation-from-scratch in ~250 steps — fast enough to watch live. (This is a scaled-down echo of a real finding: masked-diffusion training schedules matter a lot.)

---

## The toy language

Each "sentence" is a structured pair, deliberately small so the model trains in seconds and every metric is exact:

```
[ source: N random glyphs ] │ [ echo: a rule applied to the source ]
   ◆ ▲ ● ■                  │   ◆ ▲ ● ■        (rule = copy)
```

You can switch the rule between **copy** and **+1 shift**. The structure means generation has a genuine global constraint (every echo glyph must match its source), so the parallel denoiser has something real to be consistent about — and the forward/backward asymmetry that exposes the reversal curse is crisp.

The machinery (masked-diffusion ELBO, bidirectional attention, confidence remasking, the absorbing-state forward process) is exactly what frontier diffusion-LLMs use — shrunk to a scale you can hold in your head and watch train in real time.

---

## Build

A single self-contained `index.html`:

- no dependencies, no build step, no network — open the file or serve the folder statically;
- all rendering is hand-drawn Canvas 2D + DOM;
- runs entirely on the CPU in pure JavaScript.

## Context

Built 2026-06-01, part of a daily series of from-scratch interactive labs on frontier ML ideas. This one tracks the **diffusion-LLM** wave that broke out of the Bay Area in 2025–26 (LLaDA · Inception Labs Mercury · Gemini Diffusion).
