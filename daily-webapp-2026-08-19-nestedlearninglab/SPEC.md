# NestedLearningLab — Specification

## The idea

An interactive, zero-dependency laboratory for **Nested Learning** — the
2026 paradigm (Behrouz et al., *"Nested Learning: The Illusion of Deep
Learning Architectures,"* NeurIPS 2025 / Google Research) that re-casts a
neural network as a set of **nested optimization problems**, each with its
own *context flow* and *update frequency*. From that lens fall three
breakthrough claims this lab reproduces from scratch, live in the browser:

1. **Optimizers are associative memories.** Momentum / Adam are not "just
   bookkeeping" — they are memory modules that *compress the stream of
   gradients* with their own gradient-descent objective.
2. **Memory is a spectrum, not two boxes.** Replace "short-term attention +
   long-term weights" with a **Continuum Memory System (CMS)**: a chain of
   modules each updating at a different *frequency*.
3. **Multi-frequency updates cure catastrophic forgetting.** Slow modules
   consolidate old knowledge while fast modules absorb new tasks — the same
   trick the brain uses across neural timescales.

The capstone is the **Hope** cell: a self-modifying recurrent unit (an
extension of Titans) whose fast weights rewrite themselves in-context.

## Why it is novel (vs. my existing 108 repos)

I already have labs for TTT, Mamba, Muon, mechanistic interp, diffusion-LMs,
BitNet, Hopfield, etc. **None** cover Nested Learning: the optimizer-as-memory
duality, the frequency-spectrum memory system, or the self-referential Hope
update. This is the freshest 2026 Bay-Area architecture story and it is
absent from the whole corpus.

## Modules (all real in-browser computation)

| # | Module | You do | It reproduces |
|---|--------|--------|---------------|
| 01 | **Optimizer = Memory** | Roll a ball down a live loss surface with SGD / Momentum / Adam; watch the momentum *memory buffer* as a compressed record of past gradients | Deep-Optimizers claim: momentum minimizes an EMA gradient-compression objective |
| 02 | **Memory Spectrum (CMS)** | Fit a signal with fast+slow structure using a chain of blocks updating at chosen periods | Frequency specialization — fast blocks grab recent detail, slow blocks the trend |
| 03 | **Forgetting Arena** | Stream a sequence of tasks into a single-timescale MLP vs a CMS model; watch retention curves diverge | Multi-frequency updates mitigate catastrophic forgetting |
| 04 | **Hope Cell** | Feed a copy/recall stream to a self-modifying fast-weight cell; watch weights rewrite themselves | Self-referential in-context associative recall (Titans → Hope) |
| 05 | **Nested Levels** | Run a bilevel meta-loop: inner loop memorizes context, outer loop learns *how* to memorize | Models as nested optimization; learning-to-learn speedup |

Modules 03–04 reuse the CMS / fast-weight primitives from 01–02, so the
"nested optimization" story is end-to-end on one engine.

## Engine

`nn.js` — a hand-written tensor + reverse-mode autodiff engine (matmul, add,
mul, relu, tanh, sigmoid, mse, softmax-cross-entropy). No frameworks, no
WebGL, no network calls. Everything trains in seconds on tiny dims so the
*mechanism* stays legible.

## Verified offline before shipping

- Module 03: CMS retains ≥ 2× more accuracy on the first task after training
  on later tasks than the single-timescale baseline.
- Module 04: Hope cell reaches > 90% associative-recall accuracy in-context
  without updating slow weights.
- Autodiff: gradient-checked against finite differences to < 1e-4.

## Stack

Single `index.html` + `nn.js` + `app.js`, canvas visualizations, zero deps.
`vercel.json`: `{"cleanUrls": true}`. MIT. Deployed to Vercel + GitHub.
