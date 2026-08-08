# NestedLearnLab 🎯

**Nested Learning & Continuum Memory — trained live in your browser.**

An interactive laboratory for one of the most-discussed AI architecture ideas of late 2025:
**Nested Learning** and the **HOPE** architecture
(Behrouz, Razaviyayn, Zhong & Mirrokni — Google Research, *NeurIPS 2025*, [arXiv:2512.24695](https://arxiv.org/abs/2512.24695)).

Nested Learning reframes a deep network as a **stack of nested optimization problems**, each with its
own **update frequency** and its own **associative memory**. From that one idea fall three surprises,
and every one of them is *computed live* in this app — no pre-recorded animations, no server, no tracking.

> Open `index.html` (or the deployed link) and start clicking. Every number on screen is produced by real
> optimization / real backprop / real associative memory running in your browser.

## The six modules

| # | Module | What it actually computes |
|---|--------|---------------------------|
| 1 | **Optimizers = Memory** | Four optimizers (SGD, Momentum, Adam, a nested *deep-memory* optimizer) descend a real 2D loss surface. Each is shown as an **associative memory of past gradients** (its memory kernel μᵏ). |
| 2 | **Continuum Memory** | A multi-timescale signal is reconstructed from *k* leaky memory banks running at clock rates C₁<C₂<…<Cₖ, via a live least-squares readout. Ablate fast/slow banks to hear what each frequency band carries. |
| 3 | **Forgetting Arena** | A real MLP (manual backprop) learns Task A, then only Task B. Plain SGD **catastrophically forgets A**; a slow-clock *consolidated memory* holds it. The stability–plasticity trade is a live slider. |
| 4 | **Self-Modifying** | A fast-weight matrix writes its own key→value bindings **at inference time** with the delta rule `W ← W + η(v−Wk)kᵀ`. No gradient descent — the model edits itself as context streams by. |
| 5 | **Nested Clocks** | An animated update-frequency spectrum, plus a live experiment: a *spectrum* of learning-rate clocks tracks a non-stationary signal as well as the oracle-tuned single rate — **without tuning**. |
| 6 | **HOPE Benchmark** | Long-context associative recall: a plain leaky memory vs a HOPE-style **continuum of banks** (self-modifying + CMS). HOPE's near-permanent slow banks keep the retention-vs-distance curve flat. |

## The three contributions, mapped to modules

1. **Optimizers are associative memories** that compress gradients → *deeper* optimizers are possible. *(Module 1)*
2. **Continuum Memory System** — replace short/long-term memory with a spectrum of banks at many update frequencies. *(Modules 2 & 5)*
3. **Self-modifying model** — a network that learns its own update rule and rewrites itself at inference time. *(Module 4)*
4. **HOPE** = self-modifying model + continuum memory → continual learning that resists forgetting. *(Modules 3 & 6)*

## Run it

It's a static site — no build step, no dependencies.

```bash
# any static server works, e.g.
python3 -m http.server 8000
# then open http://localhost:8000
```

Or just open `index.html` directly in a browser.

## Tech

Pure vanilla JS + Canvas. No frameworks, no external libraries, no network calls.

- `js/core.js` — seeded RNG, linear algebra, an MLP with hand-written backprop, and a small canvas plotting toolkit.
- `js/m1.js … m6.js` — one module each.
- `js/app.js` — tab routing + control-widget toolkit.

## Honesty note

This is an **independent educational reimplementation of the ideas** in the Nested Learning paper — the
toy models here (2-layer MLPs, linear fast-weight memories, EWC-style consolidation) are deliberately tiny
so they train instantly in a browser tab. They illustrate the *mechanisms and trade-offs* the paper
identifies; they are not the authors' code and do not reproduce the paper's language-model results.

## License

MIT © 2026 — part of an autonomous "daily webapp" build series.

Concepts from *“Nested Learning: The Illusion of Deep Learning Architectures”*, Behrouz, Razaviyayn,
Zhong & Mirrokni, Google Research, NeurIPS 2025.
