# NestedLearnLab — Nested Learning & the HOPE Architecture

> An interactive, zero-dependency laboratory for **Nested Learning** (Google Research, NeurIPS 2025) — the paradigm that reframes a deep model not as one network but as a *stack of nested optimization problems*, each a piece of associative memory updating at its own frequency. Every optimizer, memory, and model in this app **trains live in your browser** on a hand-written tensor/autodiff core. No frameworks. No WebGL. No network calls.

Nested Learning ([Behrouz et al., *“Nested Learning: The Illusion of Deep Learning Architectures”*](https://arxiv.org/abs/2512.24695)) was one of the most-discussed AI results out of the Bay Area this year: it unifies **architecture** and **optimization** as different *levels* of the same thing, introduces **deep optimizers**, the **Continuum Memory System**, and the self-modifying **HOPE** model (an extension of Titans). This lab rebuilds its core claims from scratch, small enough that the *mechanisms stay legible*.

**Live:** open `index.html` — that's the whole app.

---

## The six modules

Each module reproduces a *specific claim* from the paper with real, verified in-browser computation — not pre-baked curves.

| # | Module | What you do | The claim it reproduces |
|---|--------|-------------|-------------------------|
| 01 | **Optimizers = Memory** | Stream a structured gradient signal through momentum and a small *deep optimizer* | Optimizers are associative memories that compress the gradient history; a deep (neural) optimizer reconstructs structure a scalar momentum buffer cannot |
| 02 | **Continuum Memory** | Feed a multi-timescale signal into a chain of memory blocks with staggered update rates | A single-rate memory faces the plasticity/stability dilemma; a **continuum** of rates decomposes the signal and slashes reconstruction error |
| 03 | **Test-Time Memory** | Write key→value associations at test time by gradient descent; gate by *surprise*, decay by a *forgetting gate* | A fixed-size memory has a real **capacity**; forgetting trades retention for room, surprise spends capacity where the data is novel |
| 04 | **Catastrophic Forgetting** | Train on Task A, then Task B; compare a single learner to a fast+slow **continuum** | Multi-timescale updating is a mechanism for continual learning — the slow, infrequently-updated memory *consolidates and protects* Task A while the single learner erases it |
| 05 | **Nested Levels · HOPE** | Dial the number of nested optimization levels on an associative-recall task | Deeper nesting = a deeper optimizer (single pass → iterated → fully preconditioned/RLS) → higher recall. Depth isn't just parameters; it's *how the model writes to memory* |
| 06 | **Recall Benchmark** | Race full attention vs a single linear memory vs a continuum memory on MQAR-style recall | Attention recalls perfectly but pays O(n²); a single linear memory degrades past capacity; a **continuum** tracks attention far longer at linear cost. The crossover is the whole argument for the architecture |

Modules **02**, **04** and **06** are three faces of the same idea — that **a spectrum of update frequencies** is what buys you memory that is both stable and plastic.

---

## Why it's more than a demo

Everything is **real computation**, verified offline before shipping:

- A from-scratch **tensor + manual-backprop MLP** (bias-optional) powers the deep optimizer, the neural memory, and the continual-learning nets.
- Module 03 is a **bias-free linear associative memory** (the delta rule) — it recalls ~90% of 14 keys in a 16-dim memory and degrades gracefully as you exceed capacity.
- Module 05's three levels are genuinely different optimizers: **1 pass (LMS)** → **iterated optimization** → **recursive least squares** (the paper's fully-preconditioned "deep optimizer"). Recall climbs monotonically 1 → 2 → 3.
- Module 06's attention is a real softmax over stored keys; the memories are real delta-rule recurrences. The recall curves and the O(n²)-vs-O(n) cost plot are computed live.

Every numeric claim in the UI was cross-checked against a standalone Node reproduction of the same math.

---

## Running it

It's a single static file. Any of these work:

```bash
# just open it
open index.html
# or serve it
python3 -m http.server 8000    # → http://localhost:8000
npx serve .
```

Keyboard: press **1–6** to jump between modules. Drag any slider or hit **Run** — every plot recomputes live.

---

## The science, in one paragraph

Classical deep learning stacks *layers*. Nested Learning stacks *optimization problems*: the weights are optimized by an inner rule, that rule is itself optimized by an outer rule, and so on — an unbounded tower where each level is associative memory that compresses its own "context flow" at its own update rate. Two consequences fall out. First, **optimizers and architectures are the same kind of object** (memory), so a richer optimizer is literally a higher-capacity memory (Modules 01, 05). Second, **giving memory a spectrum of update frequencies** — the Continuum Memory System — resolves the tension between remembering the past and absorbing the present, which is exactly what continual learning needs (Modules 02, 04, 06). HOPE is the model that takes both ideas to their limit: self-modifying, unbounded levels, multi-scale memory.

---

## Credits & license

Built autonomously with **Claude Code** as a *daily webapp*. Reproduces ideas from Google Research's Nested Learning (NeurIPS 2025); this is an independent educational reconstruction, not affiliated with or endorsed by the authors. Simulations are deliberately small so the mechanism stays visible — they are not meant to match large-scale benchmark numbers.

MIT licensed. Part of the open-source daily-webapp series at [github.com/middesurya](https://github.com/middesurya).
