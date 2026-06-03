# DiffuLM Lab — Diffusion Language Models & Parallel Decoding Laboratory

> An interactive, zero-dependency laboratory for **diffusion language models (dLLMs)** — the architecture behind 2026's
> speed revolution (**Mercury 2**, **Gemini Diffusion**, **LLaDA**, **Seed Diffusion**). A real masked-diffusion
> transformer **trains live in your browser** on a hand-written autodiff engine, then generates text by **parallel
> unmasking**. No frameworks, no WebGL, no network calls.

Autoregressive LLMs write one token at a time, left to right. Diffusion LLMs start from a sequence of `[MASK]` tokens and
**refine every position at once**, committing the most confident predictions and re-masking the rest — reaching 1,000+
tokens/sec and 5–10× lower latency than equally-sized autoregressive models. This lab rebuilds that mechanism from
scratch, small enough that you can *watch* the tradeoff that the whole field is racing to optimize.

**Live:** open `index.html` — that's the whole app.

---

## The six modules

| # | Module | What you do | The result it reproduces |
|---|--------|-------------|--------------------------|
| 01 | **Forward Process** | Scrub diffusion time and watch a sentence dissolve into `[MASK]` | Absorbing-state (D3PM/MDLM) corruption; linear vs cosine masking schedules `α(t)` |
| 02 | **Train a dLLM** | Train a bidirectional transformer live with the masked-diffusion loss | Loss ↓, masked-token accuracy ↑, and adjective-agreement emerging *after* the local grammar |
| 03 | **Parallel Unmasking** | Generate from all-`[MASK]`; pick steps, temperature, reveal order | Confidence-based parallel decoding; text crystallizing out of noise step by step |
| 04 | **AR vs Diffusion** | Run the *same* model under left-to-right vs parallel schedules | Autoregression is a special case of diffusion; NFE (latency) drops several-fold |
| 05 | **Quality vs Compute** | Sweep the step budget 1→8 and measure quality on a fresh batch | The fundamental dLLM curve: grammar saturates instantly, the non-local rule needs more steps |
| 06 | **Theory & 2026** | Read the math and the landscape | Absorbing-state ELBO, any-order autoregression, and the real systems this mirrors |

Modules **03**, **04** and **05** all decode the **same** network you train in **02** — the parallel-vs-sequential story
is end-to-end on one model.

---

## Why it's more than a demo

Everything is **real computation**, verified offline before shipping:

- The model is a true **bidirectional transformer** (~18k parameters: token + learned positional embeddings, one
  multi-head self-attention block with **no causal mask**, a GELU MLP, layernorms, unembedding) trained by a hand-written
  reverse-mode **tensor autodiff** engine.
- Trained on a toy 8-slot grammar with one deliberately **non-local dependency** — the two adjectives must agree. Local
  grammar is learnable from per-position marginals; agreement *requires attention across positions*. That is what makes
  the parallel-vs-sequential tradeoff **measurable** rather than cosmetic.
- The measured result (reproduced live in ~6 seconds of training): at **1 step** (fully parallel) adjective agreement
  sits near chance (~12–30%); by **8 steps** it reaches **100%**, while grammaticality stays ~100% throughout. This is
  the discrete analogue of the classic "parallel sampling ignores joint structure" result — and exactly the gap that
  `Learn2PD`, `dParallel`, and self-speculative decoding attack.

## The engine

A ~250-line reverse-mode **tensor autodiff** engine written for this page:

- Differentiable ops: `matmul`, `add`, `addBias`, `scale`, `transpose`, `gelu`, row-wise `softmax`, `layernorm`,
  `gather` (embeddings), column slice/concat (multi-head), and a masked, weighted `crossEntropy`.
- **Adam** optimizer with bias correction.
- Training is **chunked across animation frames**, so the page stays responsive while the model learns.

```
Stack:  single index.html · vanilla JS · Canvas 2D · dark UI · 0 dependencies
Model:  bidirectional masked-diffusion transformer · ~18k params · trains in-browser
```

## The 2026 context

Diffusion LLMs went from research curiosity to product in 2026. **Inception Labs** (a Stanford spin-out co-founded by
Stefano Ermon) shipped **Mercury** and then **Mercury 2**, the first *reasoning* diffusion LLM (~1,196 tok/s on
Blackwell). **Google DeepMind**'s **Gemini Diffusion** demonstrated 1,000+ tok/s; **LLaDA** showed dLLMs obey
autoregressive-style scaling laws; **Seed Diffusion** pushed the speed/quality frontier; and **vLLM** added diffusion
serving support. The thesis underneath all of it: frontier quality increasingly comes from test-time compute, and
diffusion spends that compute **in parallel** — reasoning-grade answers inside a real-time latency budget. This lab lets
you stress-test that thesis with 18k parameters.

## Run locally

It's a static file — just open it:

```bash
# any of:
open index.html
python3 -m http.server 8000   # then visit http://localhost:8000
```

## License

MIT.
