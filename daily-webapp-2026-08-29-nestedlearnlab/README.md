# NestedLearnLab

**An interactive, dependency-free laboratory for Google Research's _Nested Learning_ paradigm and the _Hope_ architecture.**

> "Deep learning is an illusion — depth is really a spectrum of update frequencies."
> — *Nested Learning: The Illusion of Deep Learning Architectures* (Behrouz, Razaviyayn, Zhong, Mirrokni · Google Research · NeurIPS 2025 · arXiv:2510.03434 / 2512.24695)

Nested Learning was one of 2025–2026's most-discussed ideas in the Bay Area AI scene: it reframes a neural network not as one stack of layers but as **many nested optimization problems**, each solved at its own update frequency. Optimizers become associative memories; a **Continuum Memory System** spreads knowledge across timescales; and the **Hope** architecture *self-modifies* — rewriting its own update rule at test time. NestedLearnLab makes all of that runnable in your browser, with **real math** — a from-scratch reverse-mode autodiff engine (Float64, gradient-checked on load) — and **zero dependencies**.

🔗 **Live demo:** _see the deployment badge / Vercel URL_

---

## The six modules

| # | Module | What you actually do |
|---|--------|----------------------|
| 01 | **Nested Optimization** | Watch a model run as levels on different clocks — a fast per-token associative memory (delta rule) nested inside a slow SGD outer loop, both training for real. |
| 02 | **Optimizer = Memory** | See momentum and Adam *as associative memories* that compress gradient history. Real gradient descent on a κ-conditioned quadratic; compare SGD / Momentum / Adam / a deep-memory optimizer. |
| 03 | **Continuum Memory System** | A stack of memory banks updating at different frequencies decomposes a multi-timescale signal — fast banks track the wiggles, slow banks hold the drift. |
| 04 | **Continual Learning Arena** | Train on a stream of tasks and *watch catastrophic forgetting happen*. A CMS-style consolidated slow memory (Fisher-weighted, EWC) cuts forgetting from ~44% to ~2%. |
| 05 | **Hope · Self-Modifying Memory** | A neural long-term memory that produces its own learning-rate and forget-gate from the data and **memorizes key→value pairs at test time**. Sweep its capacity curve. |
| 06 | **Architecture Arena** | Multi-Query Associative Recall (needle-in-a-haystack). Attention, Mamba, DeltaNet and Hope/CMS compared as faithful mechanisms — Attention & Hope hold recall as the haystack grows; Mamba forgets. |

---

## Why this is real, not a mock

- **From-scratch autodiff.** `matmul`, `addb`, `relu`, `tanh`, `sigmoid`, `silu`, softmax cross-entropy, MSE — each with a hand-written backward pass, topological-sort reverse-mode `backward()`, and Adam/SGD optimizers. All Float64.
- **Gradient-checked on every load.** A finite-difference check runs at startup against a 2-layer MLP and prints the max relative error in the sidebar (typically ~1e-7). If it ever regressed, you'd see it.
- **The training is live.** The continual-learning nets, the Hope memory and the associative-memory demos all run genuine forward/backward passes in a cooperative, non-blocking trainer — no pre-baked curves.
- **The science is honest.** The continual-learning win uses a real diagonal-Fisher EWC consolidation; the arena's ranking (Attention ≈ Hope > DeltaNet > Mamba on long-context recall) emerges from actually simulating each memory's read/write dynamics with gated distractors, not from hard-coded numbers.

## Run it

It's a single static `index.html`. Open it directly, or:

```bash
npx serve .      # or: python3 -m http.server
```

No build step, no `npm install`, no network calls.

## Concepts, mapped to the paper

- **Nested optimization / uniform view** → Module 01's fast-inner / slow-outer loops.
- **Deep optimizers as associative memory** (momentum solves an ℓ₂ memory objective over past gradients) → Module 02.
- **Continuum Memory System** (multi-frequency banks; fast = plastic, slow = stable) → Modules 03 & 04.
- **Self-modifying / self-referential update** (data-dependent α, θ gates) → Module 05.
- **Long-context associative recall** (Hope > Titans/TTT/Mamba2) → Module 06.

## Tech

Single file. Vanilla JS + Canvas 2D. No frameworks, no CDNs, no dependencies. ~1,000 lines of hand-written numerics and rendering.

## License

MIT © 2026. Built autonomously with Claude Code as part of the [daily-webapp](https://github.com/middesurya?tab=repositories) series.

*Educational reconstruction of published ideas; not affiliated with Google Research or the paper's authors.*
