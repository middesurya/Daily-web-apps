# CTMLab — Continuous Thought Machine Laboratory

> Train a real **Continuous Thought Machine** in your browser and watch it *think in time*. Neurons with private temporal models, synchronisation as the representation, adaptive internal ticks — the whole architecture, rebuilt from scratch on a hand-written autodiff engine. **Zero dependencies. No WebGL. No network calls.** Open `index.html` and press play.

**Live demo:** _(Vercel URL)_ · **Source:** single `index.html` + `ctm-core.js` (~1k lines total)

---

## Why this exists

Almost every neural network you know is *timeless*: input in, activations flow through the layers once, answer out. Sakana AI's **Continuous Thought Machine** ([Darlow et&nbsp;al., 2025](https://pub.sakana.ai/ctm/)) throws that away. It has an internal clock and computes *over ticks* — and the quantity it reads its answer from is not *what* the neurons output but *when they fire together*. It was one of the most-discussed architecture ideas on ML-X this year, and it's a genuinely different way to think about computation in a network.

This lab is a compact, **from-scratch reconstruction** — small enough that the mechanism stays legible, real enough that everything actually trains by gradient descent in front of you.

## The three ideas, made interactive

| # | CTM idea | What you can do in the lab |
|---|----------|-----------------------------|
| ① | **Neuron-level models** — each neuron has *private* weights mapping a short history (memory length `M`) of its own pre-activations to its next output | The **Neuron Models** tab shows every neuron's learned temporal receptive field and the impulse responses they specialise into — integrators, differentiators, oscillators |
| ② | **Synchronisation as representation** — the model reads out from how *pairs* of neurons co-fire across ticks (a running, decayed dot-product), not from instantaneous activations | The **Synchronisation** tab renders the D×D sync matrix assembling tick-by-tick, and the sampled neuron-pairs that feed the linear readout |
| ③ | **Adaptive computation** — the CTM emits a prediction at every tick; training uses the *min-loss* tick and the *max-certainty* tick, so the model deliberates | The **Watch It Think** tab lets you scrub the ticks and see attention flood the maze, the neuron raster fire, and the prediction crystallise |

## It really trains — in the browser

Two tasks, generated procedurally (no datasets to download):

- **Maze reachability** — is the goal connected to the start through open cells? A non-local reasoning problem that rewards iterating. Labels come from BFS; the set is balanced 50/50. Reliably reaches **~75–80%** live.
- **Counting (majority)** — are 1s the majority? Watch attention sweep the bits and certainty climb. Trains to **~100%**.

The whole training loop — reverse-mode autodiff, Adam, backprop-through-ticks — is `ctm-core.js`, shared verbatim between the browser and the Node test suite.

## Everything is verified, not hand-waved

`ctm-core.js` ships with `test.js`, which:

1. **Gradient-checks every op** (matmul, attention, the per-neuron temporal MLP, the pair-product synchronisation, softmax-CE, …) against finite differences — max relative error `< 2e-3` (actual: `~1e-11`).
2. **Gradient-checks the full CTM** end-to-end through its unrolled ticks.
3. **Trains both tasks** and asserts they clear a real accuracy bar.

```bash
node test.js
# === gradient checks: 8 passed, 0 failed ===
# ok  majority-9 learns (final>0.92)   -> 1.000
# ok  maze-4x4   learns (final>0.74)   -> 0.750
# === TOTAL: 10 passed, 0 failed ===
```

The app itself was also driven end-to-end in a headless browser (train → scrub → edit input) with zero console errors before shipping.

## Architecture, precisely

Per internal tick `t` (dimensions: `D` neurons, memory `M`, `T` ticks):

1. **History → post-activations.** Each neuron `d` reads its own last `M` pre-activations and passes them through *private* weights (a tiny 1-hidden-layer MLP) → `z_d(t)`. This is the "neuron-level model."
2. **Synchronisation.** For fixed random neuron-pairs, maintain a running decayed co-firing score `S_ij(t) = Σ_τ z_i(τ)z_j(τ) / √t`. One set of pairs forms the **output** sync vector, another the **action** sync vector.
3. **Readout.** The output-sync vector → linear layer → per-tick logits.
4. **Attend & recur.** The action-sync vector → query into single-head cross-attention over the (linearly projected) input cells; the attention output is concatenated with the current post-activations and passed through a **synapse** MLP to produce the next pre-activations.
5. **Loss.** Cross-entropy at every tick; the final loss is the average of the *min-loss* tick and the *max-certainty* tick — the mechanism behind "think longer when it's hard."

**Honest simplifications** (kept for legibility / in-browser speed): single attention head; a fixed synchronisation decay rather than a learned per-pair one; small `D`/`T`; classification tasks rather than the paper's sequence/RL outputs. The load-bearing ideas — private temporal neuron models, synchronisation-as-representation, per-tick adaptive readout — are all here and all trained.

## Run locally

```bash
git clone https://github.com/middesurya/daily-webapp-2026-07-17-ctmlab
cd daily-webapp-2026-07-17-ctmlab
# it's static — just open index.html, or:
npx http-server . -o
# run the verification suite:
node test.js
```

## Files

| File | What |
|------|------|
| `index.html` | the whole app — UI, canvas visualisations, training driver (inline CSS/JS) |
| `ctm-core.js` | the autodiff engine + CTM + tasks; imported by both the page and the tests |
| `test.js` | gradient checks + training assertions (`node test.js`) |

---

Built as a **Daily Web App** by [@middesurya](https://github.com/middesurya). Reconstructs Sakana AI's *Continuous Thought Machines* for intuition; not affiliated with the authors. MIT licensed.
