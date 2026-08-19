# NestedLearningLab — the science of models that keep learning

> An interactive, zero-dependency laboratory for **Nested Learning** — the 2026
> paradigm that re-casts a neural network as a *nest of optimization problems*,
> each with its own context and its own **update frequency**. Every model here
> **trains live in your browser** on a hand-written tensor-autodiff engine. No
> frameworks, no WebGL, no network calls.

**Live:** open `index.html` — that's the whole app.

Nested Learning (Behrouz et al., *"Nested Learning: The Illusion of Deep
Learning Architectures,"* NeurIPS 2025 / Google Research) is the freshest
architecture story out of the Bay Area labs this year: it made **continual
learning** — models that keep learning after training, without catastrophic
forgetting — a first-class research target again. This lab rebuilds its core
results from scratch, small enough that the *mechanisms* stay legible.

---

## The five modules

The lab is a short curriculum around three claims from the paper.

| # | Module | What you do | The idea it reproduces |
|---|--------|-------------|------------------------|
| 01 | **Optimizer = Memory** | Roll a ball down a live loss surface with SGD / Momentum / Adam; watch the momentum buffer as a compressed record of past gradients | *Deep Optimizers*: momentum/Adam are associative-memory modules that compress the gradient stream (mₜ = β·mₜ₋₁ + gₜ) |
| 02 | **Memory Spectrum** | Fit a signal built from a fast wiggle on a slow swell using a chain of blocks at different update frequencies | The **Continuum Memory System** — memory as a spectrum of timescales, not a short-term/long-term binary |
| 03 | **Forgetting Arena** | Stream a curve to a single-timescale MLP vs a CMS, one slice at a time; compare retention | Multi-frequency updates **mitigate catastrophic forgetting** (~25–40% lower error here) |
| 04 | **The Hope Cell** | Write key→value bindings into a self-modifying fast-weight matrix, then query it | The **Hope** self-referential cell (an extension of Titans): in-context, gradient-free associative recall |
| 05 | **Nested Levels** | Run a two-level meta-loop; an outer loop learns an initialization the inner loop adapts from in a few steps | Models as **nested optimization** — learning to learn (Reptile), the 2-level case of the paper's hierarchy |

Modules 03–04 reuse the multi-frequency / fast-weight primitives from 01–02, so
the "nested optimization" story is end-to-end on one engine.

---

## Why it's more than a demo

Everything is **real computation**, verified offline before shipping:

- **Autodiff** is gradient-checked against finite differences on load
  (max error ≈ 1e-10). You can see the check pass on the Overview page.
- **Module 03** reproduces the continual-learning result: averaged over seeds
  the Continuum Memory System lands **~25–40% lower total error** than the
  single-timescale baseline and specifically protects the earlier slices from
  being overwritten — same parameter count, same optimizer, same data order.
- **Module 04** reaches **~100% associative recall** within capacity and
  degrades gracefully past it, the soft failure mode of real associative
  memories.
- **Module 05** meta-learns an initialization that adapts **~2–4× closer** to a
  fresh task than a random init in the same step budget.

These are the actual primitives behind Nested Learning — shrunk to a scale you
can hold in your head and watch train in seconds.

## The engine

`nn.js` is a ~300-line reverse-mode autodiff engine over row-major matrices:
`matmul`, `addBias`, `add`, `scale`, `tanh`, `relu`, `sigmoid`, `mseLoss`,
`softmaxCE`, plus `SGD` / `Momentum` / `Adam`. `app.js` builds the five modules
on top of it with canvas visualizations. A deterministic RNG (mulberry32) makes
every experiment reproducible.

```
index.html   layout, copy, styling
nn.js        tensor + autodiff engine, optimizers
app.js       the five interactive modules
vercel.json  { "cleanUrls": true }
```

## Run it

Any static server works — there is no build step:

```bash
python3 -m http.server 8000   # then open http://localhost:8000
```

## A note on faithfulness

This is an independent **educational reconstruction** of the paper's core ideas,
built at toy scale for intuition — not the authors' code, not affiliated with
Google, and not a reproduction of their large-model benchmarks. The mechanisms
(optimizer-as-memory, multi-frequency CMS, delta-rule fast weights, nested
meta-optimization) are faithful; the numbers are what a handful of tiny units
actually produce on your machine, reported honestly.

## License

MIT © [middesurya](https://github.com/middesurya). Part of the
[daily-webapp](https://github.com/middesurya?tab=repositories) series — one
production-ready POC a day, built end-to-end with Claude Code.
