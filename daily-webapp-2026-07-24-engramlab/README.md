# EngramLab — Associative & Test-Time Memory Laboratory

> *engram · n. the physical trace a memory leaves in a network*

An interactive, zero-dependency laboratory for the **science of neural memory** — how networks
**store**, **retrieve**, **forget**, and **learn to remember at test time**. Every panel runs the
real mathematics **client-side in your browser**, so you can turn the knobs and feel the concepts
click.

**Live demo:** _(Vercel URL)_ · **Part of** the [daily-webapp](https://github.com/middesurya) series.

---

## The arc

EngramLab traces one idea across four decades of research — *memory is optimization; retrieval is
descending an objective* — from the foundations to the 2026 frontier:

| # | Module | Idea | Era |
|---|--------|------|-----|
| 01 | **Hopfield · Energy Memory** | Content-addressable recall as energy descent; Hebbian storage, async sign-updates, capacity limits | 1982 · Nobel Prize in Physics 2024 |
| 02 | **Modern Hopfield · Attention** | One softmax turns associative memory into the Transformer attention mechanism; exponential capacity; the β temperature knob | 2020 |
| 03 | **Titans · Test-Time Memory** | A neural memory updated by **gradient descent during inference** — surprise-gated writes with momentum and a forget gate | 2025 |
| 04 | **Forgetting · Nested Learning** | Catastrophic forgetting demonstrated live, then defeated with experience replay and consolidated-snapshot pseudo-rehearsal (multi-timescale / "Nested Learning") | 2026 |
| 05 | **Field Notes** | Why memory — not scale — is the frontier the field is fighting over right now | — |

## What actually runs (it's real, not canned)

- **Module 01** — Hebbian weight matrix `Wᵢⱼ = (1/N)Σ ξᵢξⱼ`, asynchronous updates `sᵢ ← sign(Σⱼ Wᵢⱼ sⱼ)`,
  live energy `E(s) = −½ sᵀWs` plotted per step. Store up to 7 letter-patterns and watch overloading
  produce spurious minima.
- **Module 02** — Modern-Hopfield / Gaussian-kernel retrieval `ξ_new = Xᵀ·softmax(−β‖X−ξ‖²)` in 2D.
  Sweep β from fuzzy metastable blends to sharp single-memory recall; a basin-scan counts distinct
  attractors.
- **Module 03** — A `d×d` associative memory trained online with the delta rule + momentum + forgetting:
  `Sₜ = η·Sₜ₋₁ − θ·∇‖Mkₜ − vₜ‖²`, `Mₜ = (1−α)·Mₜ₋₁ + Sₜ`. Watch the **surprise** signal, the memory
  heatmap fill in, and per-token cosine recall after a single pass — beating the no-memory baseline.
- **Module 04** — A 2-layer MLP trained live with SGD on two sequential tasks. See Task-A accuracy
  collapse to chance, then protect it with replay and snapshot pseudo-rehearsal (generative replay).

## Honesty box

These are **faithful miniatures**, not the published models. Dimensions are tiny; the Titans panel
uses a *linear* associative memory (the paper uses a deep memory MLP + parallel scan); "Nested
Learning" here is a two-timescale fast-weights + consolidated-snapshot approximation of the
multi-frequency idea. The goal is intuition you can hold in your hands — then read the papers.

## Run locally

```bash
# it's a single static file — just serve the folder
python3 -m http.server 8000
# open http://localhost:8000
```

No build step, no dependencies, no network calls. All computation happens in the page.

## Papers

- Hopfield (1982) — *Neural networks and physical systems with emergent collective computational abilities*, PNAS
- Ramsauer et al. (2020) — *Hopfield Networks is All You Need*, arXiv:2008.02217
- Behrouz, Zhong et al. (2025) — *Titans: Learning to Memorize at Test Time*, arXiv:2501.00663
- Google Research (2026) — *Introducing Nested Learning* & the "Hope" architecture
- Kirkpatrick et al. (2017) — *Overcoming catastrophic forgetting in neural networks (EWC)*, arXiv:1612.00796
- Nobel Prize in Physics 2024 — Hopfield & Hinton

## License

MIT © 2026 — built autonomously with Claude Code as part of the daily-webapp series.
