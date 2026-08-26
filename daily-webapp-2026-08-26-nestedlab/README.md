# NestedLab — Nested Learning & Continuum Memory Laboratory

> An interactive, zero-dependency laboratory for **Nested Learning** — the 2026 paradigm from Google Research that dissolves the line between "architecture" and "optimizer" by treating a deep model as a stack of **associative memories, each ticking at its own clock**. Every model in this app **trains live in your browser** on a hand-written engine. No frameworks, no WebGL, no network calls.

Nested Learning (*"The Illusion of Deep Learning Architectures,"* Behrouz et al., Google Research, Nov 2025) became one of the most-discussed AI-architecture threads on X and across the Bay Area labs in late 2025 → 2026: it reframes the entire training stack — attention, feed-forward weights, and even the optimizer — as **nested optimization problems** solving *associative-memory* objectives at different update frequencies. Its proof-of-concept, **HOPE**, is a self-modifying network built on the **Titans** long-term memory. This lab rebuilds the paradigm's load-bearing ideas from scratch, small enough that the *mechanisms* stay legible.

**Live:** open `index.html` — that's the whole app.

---

## The six modules

The lab is a curriculum. Everything below is a special case of **one** update rule — a memory `M` that stores key→value pairs by descending an inner loss `ℓ = ½‖M·k − v‖²`, with optional momentum and forgetting:

```
Sₜ = ∇_M ℓ = (M·kₜ − vₜ)·kₜᵀ          ← the "surprise" (a gradient)
sₜ = η·s_{t-1} − θ·Sₜ                   ← momentum on surprise
Mₜ = (1 − αₜ)·M_{t-1} + sₜ              ← forgetting + write
```

| # | Module | What you do | The result it reproduces |
|---|--------|-------------|--------------------------|
| 01 | **Associative Memory** | Store key→value pairs with the Hebbian, **delta**, or ridge rule; overload past the dimension | Delta rule hits recall cosine `1.00`; capacity breaks near `#pairs ≈ dim` — the crowding limit behind every attention head |
| 02 | **Optimizers = Memory** | Race SGD vs **Momentum** vs a **deep** (Adam-like) optimizer on an ill-conditioned bowl | Momentum *is* an associative memory of gradients; the memory-based optimizers beat SGD by **~10×** on conditioning |
| 03 | **Titans · Surprise** | Stream tokens into a memory that writes itself at **test time** from surprise + momentum + forgetting | Surprise **spikes 3×** on the rare "needle"; Titans recalls it at `0.95` where a uniform write-everything memory drowns to `0.11` |
| 04 | **Continuum Memory** | Run a spectrum of leaky memories at frequencies `1, C, C², …` and decompose a multi-band signal | A clean **diagonal** band-capture matrix — each timescale of memory claims its own timescale of the world |
| 05 | **HOPE · Self-Modify** | Toggle **self-modification**: the memory produces its own write-gate from its surprise, and re-tunes itself when the world flips | The self-produced gate stays flat, **spikes at the task switch**, then relaxes; recovery error drops **~19%** vs a fixed rule |
| 06 | **Continual Learning** | Train Task A, then Task B; slide the consolidation strength `λ` | A slow importance-weighted **consolidation memory** keeps Task-A accuracy at `0.82` where a single fast memory forgets to `0.69` |

Module 03's Titans memory is exactly what Module 05's HOPE is built from; Module 04's continuum is the mechanism behind Module 06's resistance to forgetting. The whole thesis of Nested Learning is those three equations above, applied at many speeds at once.

---

## Why it's more than a demo

Everything is **real computation**, verified offline before shipping (see `BUILD_REPORT.md`). The engine — deterministic RNG, dense matrix ops, a Gauss-Jordan inverse for the ridge solution, online associative-memory updates, and a logistic head for the continual-learning tasks — is a few hundred lines of dependency-free JavaScript. Move any slider and the underlying model **retrains on the spot**; the numbers on screen are the numbers the math produces, not a scripted animation.

The build was validated three ways: the engine's self-test in Node (convergence and separation checks for all six modules), a syntax pass (`new Function(script)`), and a headless-Chromium run that clicks every tab, drives the sliders, and asserts zero console errors while reading the live readouts back out.

## What this lab is (and isn't)

It is an **educational reconstruction** of the *ideas* in Nested Learning, Titans, and HOPE — the associative-memory kernel, surprise-as-gradient, multi-timescale consolidation, and self-modification — at a scale you can watch. It is **not** a reimplementation of the original models or their reported benchmarks. Where a mechanism involves a genuine trade-off (Module 06's stability–plasticity tension), the lab shows the trade-off honestly rather than hiding it.

## Run it

```bash
# it's a single static file — any of these works:
open index.html                      # macOS
python3 -m http.server 8000          # then visit http://localhost:8000
```

No build step, no dependencies, works fully offline.

---

## References & lineage

- A. Behrouz, M. Razaviyayn, et al. — *"Nested Learning: The Illusion of Deep Learning Architectures"* (Google Research, 2025)
- A. Behrouz, P. Zhong, V. Mirrokni — *"Titans: Learning to Memorize at Test Time"* (2025)
- Related memory/optimizer lineage: DeltaNet / Gated DeltaNet, Muon, Fast-Weight Programmers, and the classic delta rule.

Part of a daily series of from-scratch interactive ML laboratories · MIT License · [github.com/middesurya](https://github.com/middesurya)
