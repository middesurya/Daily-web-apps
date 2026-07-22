# DiffuScope — a Diffusion Language Model that trains in your browser

> A zero-dependency lab for **masked diffusion language models** — the non-autoregressive
> approach behind 2026's fastest text generators. A real bidirectional transformer **trains live
> in your tab** on a hand-written autodiff engine, then generates text by **parallel denoising**.
> No frameworks, no WebGL, no network calls. Open `index.html` — that's the whole app.

Autoregressive LLMs (GPT-style) write text left-to-right, one forward pass per token. **Diffusion
language models** — LLaDA, Mercury, Gemini Diffusion, and the wave of 2026 "masked diffusion"
papers ("Time Is a Feature," progressive token evolution) — do something different: they start from
a page of `[MASK]` and **denoise the entire sequence in parallel**, committing the tokens they're
most confident about first. DiffuScope rebuilds that mechanism from scratch, small enough that you
can *watch it think*.

**Live:** open `index.html`.

---

## The six tabs

| # | Tab | What you do |
|---|-----|-------------|
| 00 | **Idea** | The one-screen intuition: autoregressive chain vs. reverse-a-corruption, and the toy language with two hidden long-range rules the model must discover. |
| 01 | **Train** | Watch a real transformer train live — masked cross-entropy + Adam on a hand-written autodiff tape. Loss curve, hyper-params, sample-any-time. |
| 02 | **Noising** | The **absorbing-state forward process**: drag the noise level `t` and see clean tokens jump to `[MASK]`. This is the corruption the model learns to reverse. |
| 03 | **Denoise** | The main event. Generate from all-`[MASK]` by **confidence-ordered parallel unmasking** (MaskGIT/LLaDA-style). Animated, with a step-by-step trace. Race *confidence* vs *left→right* order. |
| 04 | **Test-time compute** | The **NFE scaling curve** everyone plots on X: spend more denoising steps → higher quality, no retraining. Sweeps validity + long-range rule satisfaction across NFE budgets. |
| 05 | **Infilling** | A diffusion superpower AR models lack: **pin** arbitrary tokens, let the model fill the rest *consistently*. Pin the object animal and watch it reason **backwards** to the subject. |
| 06 | **Under the hood** | The full stack, honestly documented — including the limits. |

---

## Why it's more than a demo

Everything is **real computation**, verified offline before shipping (see `BUILD_REPORT.md`):

- A ~**39k-parameter** 2-layer, 4-head **bidirectional** transformer trains from loss **4.4 → ~0.4**
  in a few hundred steps — live, in your browser, in well under a minute.
- Generation reproduces the canonical **test-time-compute tradeoff**: with 1 fully-parallel step the
  model is fast but globally inconsistent (~10–25% valid); at 8 steps it reaches **100% valid**. The
  curve rises monotonically — the diffusion cousin of reasoning-model compute scaling.
- The toy language hides two **long-range constraints** (a color-copy spanning the whole sentence, and
  an animal-pairing map). The model is never told them; it discovers them from data — and can only
  *satisfy* them when you give it enough denoising steps. That's the whole point rendered visible.
- **Infilling** works backwards through the learned rules: pin the object to `wolf`, and the model
  infers the subject must be `fox`.

These are the exact primitives of production diffusion LLMs — parallel denoising, confidence
ordering, NFE scaling, any-order infilling — shrunk to a scale you can hold in your head.

## The engine

A compact reverse-mode **tensor autodiff** written for this page:

- **Ops:** `matmul`, `addBias`, `add`, `scale`, `relu`, `layernorm`, multi-head `attention`
  (bidirectional), column `slice`/`concat`, `embed` (gather), and masked `cross-entropy`.
  Each op registers a backward closure on a tape; backprop replays it in reverse.
- **Adam** with bias correction; gradients averaged over the minibatch.
- **Absorbing-state masked-diffusion** training objective: mask each token with prob `t∼U(0,1)`,
  reconstruct the masked positions only.
- **MaskGIT-style sampler**: cosine commit schedule, confidence-ordered unmasking, temperature.

```
Stack:  single index.html · vanilla JS · Canvas 2D · dark UI · 0 dependencies
Model:  embed(15→48) + learned pos → 2 × [bi-attn(4 heads) + MLP(96)] → head(48→15)
Task:   an 8-token toy language (vocab 15) with two hidden long-range rules
```

## Run locally

It's a static file — just open it:

```bash
open index.html                 # or:
python3 -m http.server 8000     # then visit http://localhost:8000
```

## Honest limits

It's a **15-word toy language**, not English — chosen deliberately so real structure stays *legible*
and training fits inside a browser tab. The *mechanisms* (parallel denoising, confidence ordering,
NFE scaling, infilling) are exactly those of production diffusion LLMs; only the scale is toy.

## License

MIT — see `LICENSE`. Part of a daily series of from-scratch AI labs at
[github.com/middesurya](https://github.com/middesurya).
