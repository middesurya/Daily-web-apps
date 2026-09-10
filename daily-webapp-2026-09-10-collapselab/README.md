# CollapseLab — Model Collapse & Recursive-Training Degradation Laboratory

> An interactive, **zero-dependency** laboratory for **model collapse**: what happens when a generative model is trained, generation after generation, on its own synthetic output. Every model here is fit by a **hand-written 1-D Gaussian-mixture EM** running live in your browser and then re-trained on the samples it just produced. No frameworks, no WebGL, no network calls.

The open web is filling with AI-generated text, and models are increasingly trained on the output of earlier models — distillation loops, synthetic-data pipelines, indiscriminate scraping. The foundational result, *AI models collapse when trained on recursively generated data* (Shumailov et al., **Nature 2024**), has become the load-bearing argument in the 2026 "we've hit the bottom of the data barrel" debate on X and in the Bay Area labs. CollapseLab rebuilds that science from scratch, small enough that the *mechanism* stays legible — and then shows you exactly what stops it.

**Live:** open `index.html` — that's the whole app.

---

## The six modules

A curriculum: each module isolates one part of the collapse story.

| # | Module | What you do | The result it reproduces |
|---|--------|-------------|--------------------------|
| 01 | **Recursion Playground** | Fit a mixture to real data, sample from the fit, re-fit on the samples — over and over. | The learned density peels away from the truth: rare modes starve first (early collapse), then everything contracts (late collapse). KL to truth climbs each generation. |
| 02 | **The Two Collapses** | Run a Monte-Carlo ensemble of the canonical collapsing-Gaussian recursion. | Variance is a positive martingale with 𝔼[σ²ₜ₊₁]=(1−1/N)σ²ₜ → **0 almost surely**; the ensemble mean tracks the (1−1/N)ᵗ theory line while chains die one by one. |
| 03 | **Accumulate vs Replace** | Same recursion, two data policies, side by side. | *Replace* diverges; *Accumulate* (keep real + add synthetic) stays **bounded** — Gerstgrasser et al.'s "breaking the curse." |
| 04 | **Three Sources of Error** | Independently inject sampling / expressivity / approximation error. | Which mechanism dominates; collapse persists even at huge N and perfect fit if any systematic drift is present. |
| 05 | **Real ⊕ Synthetic Mixing** | Sweep the fresh-real-data fraction φ per round (31 runs). | A **stabilization knee** — even ~10–20% real data per round slashes terminal error (Alemohammad et al., self-consuming loops). |
| 06 | **The Data Barrel** | Simulate the web corpus as the synthetic share grows year over year, with/without a provenance filter. | Ecosystem-scale diversity collapse; curation/provenance as the intervention behind the "data barrel" anxiety. |

Modules 01 & 03 share one recursion engine; 02 uses the exact single-Gaussian example from the Nature paper; 04–06 layer parameters on top.

---

## Why it's more than a demo

Everything is **real computation**, verified offline before shipping:

- **Seedable RNG** (Mulberry32) + standard-normal via **Box–Muller**.
- **1-D Gaussian-mixture EM** fit from scratch (responsibilities, M-step, variance floor, weight renormalization) — refit every single generation.
- **Metrics** computed each step: sample variance/σ, grid-estimated **KL(truth‖model)**, sorted-quantile **Wasserstein-1**, tail mass beyond the truth's central 95%, and effective mode count (density-peak detection).
- The collapsing-Gaussian module reproduces the analytic **(1−1/N)ᵗ** variance-decay law and overlays it on the empirical ensemble mean.

Numeric sanity checks that gate every build (see `BUILD_REPORT.md`): the truth density integrates to 1.000; REPLACE KL rises ≥5× while ACCUMULATE stays bounded; the φ-sweep is monotone; the Gaussian ensemble mean decays for every N.

---

## The science

1. Shumailov, Shumaylov, Zhao, Papernot, Anderson, Gal — *AI models collapse when trained on recursively generated data*, **Nature 631 (2024)**.
2. Gerstgrasser, Schaeffer, et al. — *Is Model Collapse Inevitable? Breaking the Curse of Recursion by Accumulating Real and Synthetic Data* (2024).
3. Alemohammad, Casco-Rodriguez, et al. — *Self-Consuming Generative Models Go MAD* (ICLR 2024).
4. Dohmatob, Feng, et al. — *A Tale of Tails / Strong Model Collapse* (2024).

---

## Run it

No build step. Open `index.html` in any modern browser, or serve statically:

```bash
npx http-server .      # then open the printed URL
```

Deployed as a static site on Vercel with `{"cleanUrls": true}`.

## Tech

Single self-contained `index.html` (~50 KB): vanilla JS numerics + hand-drawn `<canvas>` plots. Zero dependencies. Works offline.

---

Built autonomously with **Claude Code** as part of the daily-webapp series. MIT License. More at [github.com/middesurya](https://github.com/middesurya).
