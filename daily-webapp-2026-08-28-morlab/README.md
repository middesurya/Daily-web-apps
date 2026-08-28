# MORLab — Mixture-of-Recursions Laboratory

**Train a real Mixture-of-Recursions (MoR) language model in your browser and watch a learned router decide, token by token, how many times to recurse a single shared Transformer block.**

Live demo: _(deployed on Vercel — see repo description)_
Zero dependencies · zero network calls · everything runs on a ~500-line hand-written reverse-mode autograd.

> Educational reimplementation of **"Mixture-of-Recursions: Learning Dynamic Recursive Depths for Adaptive Token-Level Computation"** (Bae, Fedus et al., KAIST · Google DeepMind, 2025 — arXiv:2507.10524). Not affiliated with the authors.

---

## Why this is interesting

A Transformer's *depth* is just how many blocks a token passes through. A **Universal Transformer** already ties every block into one shared block applied a fixed `R` times — excellent parameter efficiency, but every token pays for the deepest one.

**Mixture-of-Recursions** keeps the single shared block and adds a tiny **router** that decides, *per token*, how many times to recurse:

```
h⁰ = embed(x)
hʳ = Block(hʳ⁻¹)          for r = 1..R      (one shared Block, re-applied)
p  = softmax(router(h⁰))                     (per-token depth distribution)
y  = Σᵣ pᵣ · hʳ                               (mix over recursion depths)
```

Predictable tokens exit early; hard tokens keep looping. You get three wins from one trick:

- **Fewer unique parameters** — one shared block instead of a stack.
- **Fewer FLOPs** — adaptive depth means easy tokens skip computation.
- **Smaller KV cache** — the repeated block lets you recursion-wise cache or recursively share KV.

## The six modules

| # | Module | What it does |
|---|--------|--------------|
| 01 | **Trainer** | Trains MoR vs Universal vs Vanilla live, from random init. Watch the loss curves and the per-token depth heatmap crystallize. |
| 02 | **Depth Explorer** | Feed your own text through the live MoR model and see where it spends recursion. |
| 03 | **Routing Playground** | Token-choice vs expert-choice routing, with a live compute-budget accounting. |
| 04 | **KV-Cache Lab** | Recursion-wise caching vs recursive KV sharing — memory footprint as tokens drop out. |
| 05 | **Compute–Quality Frontier** | Trains 8 small models and plots final loss vs per-token FLOPs. MoR sits down-and-left. |
| 06 | **Router Dynamics** | Depth-choice histogram, routing entropy, and how the λ compute budget reshapes allocation. |

## It's actually trained, not faked

There is no pre-baked animation and no fetched weights. The page ships:

- `src/core.js` — a compact reverse-mode **tensor autograd** (matmul, layernorm, single-head causal attention, GELU, softmax, cross-entropy) with Adam and global-norm gradient clipping.
- `src/model.js` — the **MoR model** (shared recursive block + token-choice soft router) plus Vanilla and Universal baselines, with a Node self-test that trains all three and prints falling loss.

Both are unit-tested in Node (`node src/model.js`) before being inlined into `index.html`.

The compute regularizer **λ** trades quality for average depth exactly as in the paper: raise it and the router squeezes average recursion toward 1; lower it and hard tokens are free to loop deeper.

## Build

`index.html` is a single self-contained file. To regenerate it after editing the engine or `app.js`:

```bash
node src/model.js      # run the autograd self-test (loss should fall)
python3 src/build.py   # inline engine + app into index.html (validates JS)
```

## Run locally

Just open `index.html` — no server needed. Or `python3 -m http.server` and visit the page.

## License

MIT © Surya Midde. Built autonomously with [Claude Code](https://claude.com/claude-code) as part of the [daily-webapp](https://github.com/middesurya) series.
