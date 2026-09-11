# ThermoLab — Thermodynamic Computing Laboratory

> Compute *with* thermal noise, not against it.

An interactive, **dependency-free** laboratory that builds the physics of **thermodynamic computing** from the ground up — from a single probabilistic bit to a working generative model — all simulated live in the browser. No libraries, no build step, no server. Just open `index.html`.

Part of the [daily-webapp](https://github.com/middesurya) series · built **2026-09-11**.

---

## Why this, why now

Digital chips burn enormous energy *fighting* the thermal noise in every transistor to keep bits crisp — then burn *more* energy running pseudo-random generators to fake the randomness that AI sampling needs. **Thermodynamic computing** inverts the deal: let transistors relax to their natural noise floor and use that randomness *directly* as the computation.

In 2026 this jumped from theory to Bay-Area silicon. On **Sep 4, 2026** Extropic announced **Z1T**, a family of transformer-like models built for **Z1** — a probabilistic chip carrying a quarter-million **p-bits** in a sparse graph (each wired to ~16 neighbors), running **chromatic Gibbs sampling** in-situ at &gt;50 MHz, with an order-of-magnitude energy pitch for the sampling that generative AI is made of. ThermoLab is a hands-on map of the physics underneath those headlines.

## The one idea

A thermodynamic computer doesn't *solve* for an answer — it *relaxes* into a probability distribution and you read off samples. That distribution is always the Boltzmann law:

```
p(s) = e^(−E(s)/T) / Z          P(s_i = 1 | rest) = σ(I_i / T)
```

Design the energy `E` so its low-energy states are the answers you want — memories, plausible images, optimization solutions — then let the hardware sample. Every module is a different `E`.

## The seven modules

| # | Module | What it does | The real simulation |
|---|--------|--------------|---------------------|
| 00 | **Overview** | The pitch and the Boltzmann law | — |
| 01 | **The p-bit** | One probabilistic bit; watch σ(I/T) emerge from raw flips | live Bernoulli sampler, running histogram, response curve |
| 02 | **Ising Sampler** | Couple thousands of p-bits into an EBM; drive it through a phase transition | 128×128 checkerboard (2-color chromatic) Gibbs, real T_c ≈ 2.269 |
| 03 | **Sampling = Compute** | Store memories in an energy landscape, recall corrupted patterns | projection-rule associative memory + simulated annealing to T→0 |
| 04 | **Denoising Model** | Train an RBM in-browser, generate glyphs from noise | real contrastive-divergence training + annealed **block Gibbs** — a working Denoising Thermodynamic Model |
| 05 | **Chromatic Gibbs** | Why graph coloring lets a chip sample massively in parallel | greedy graph coloring + parallel update wavefront + Langevin SDE cloud |
| 06 | **Energy Ledger** | Transparent order-of-magnitude GPU vs TSU joules | editable energy model down to the Landauer floor (k_B·T·ln2) |

## Notes on honesty

Everything here is a **genuine simulation**: the p-bits really flip, the Ising lattice really thermalizes, the associative memory uses the **projection (pseudo-inverse) learning rule** so stored patterns are exact fixed points, and the RBM in module 04 really trains with contrastive divergence and generates by block Gibbs sampling. Numbers labeled *illustrative* (the energy ledger) use **transparent, editable constants** — treat that module as intuition, not a datasheet. The ~10²–10⁴× figures come from Extropic's public claims and are shown with the assumptions that produce them so you can pressure-test them yourself.

## Run locally

```bash
# it's a single static file — any of these work:
open index.html                 # macOS
python3 -m http.server 8000     # then visit http://localhost:8000
```

## Concepts touched

p-bit · Thermodynamic Sampling Unit (TSU) · Boltzmann distribution · Ising / energy-based model · chromatic (block) Gibbs sampling · graph coloring · phase transition & critical temperature · associative memory · projection learning rule · simulated annealing · Restricted Boltzmann Machine · contrastive divergence · Denoising Thermodynamic Model (DTM) · Langevin dynamics · Landauer limit.

## License

MIT — see repository root. Built as an open experiment; inspired by the 2026 wave of thermodynamic hardware (Extropic Z1 / Z1T). Not affiliated with Extropic.
