# DiffuLangLab 🌫️➡️📝

**Train a real masked *diffusion* language model in your browser — and watch text
generate in parallel, any order.** No frameworks, no CDN, no GPU: a from-scratch
reverse-mode autograd engine trains a bidirectional Transformer live, in pure JavaScript.

> Autoregressive LLMs write one token at a time, left to right. **Diffusion LMs (dLLMs)**
> start from a fully-masked sentence and reveal every position *in parallel*, refining
> over a handful of denoising steps. In 2026 this went production — **LLaDA 2, Inception
> Mercury 2, Google Gemini Diffusion, NVIDIA diffusion Nemotron** — hitting 1,000+ tokens/sec.
> DiffuLangLab builds one small enough to watch think.

![DiffuLangLab — parallel denoising](screenshot.png)

## The seven modules

| # | Module | What you do |
|---|--------|-------------|
| 00 | **Overview** | The absorbing-state (masked) diffusion recipe + the 2026 case for parallelism. |
| 01 | **Forward Corruption** | Mask a sentence at any noise level `t`; linear vs cosine schedule; see the whole `t=0→1` trajectory. |
| 02 | **Train the Predictor** | **Actually train** a ~40k-param bidirectional Transformer — live loss, masked accuracy, sample grammaticality. Tune layers / d_model / heads / batch / lr. |
| 03 | **Parallel Denoising** | Generate from all-`[MASK]`, committing the most-confident tokens each step. Watch the confidence-ordered reveal — *not* left-to-right. |
| 04 | **Diffusion vs Sequential** | Race the same model decoded sequentially (8 passes) against parallel diffusion (K passes). |
| 05 | **Any-Order Infilling** | Clamp any slots and fill the blanks bidirectionally — something a left-to-right model can't do in one pass. |
| 06 | **Decoding Lab** | Sweep steps / temperature / strategy and chart **joint coherence vs per-token validity** — the exact speed/quality frontier 2026 papers chase. |

## How it actually works

- **Forward process** — each token is replaced by `[MASK]` independently with probability
  `t` (an absorbing Markov chain). Training samples `t ∼ U(0,1)` per example.
- **Model** — a **bidirectional** Transformer (multi-head self-attention with *no causal
  mask*) predicts the original token at every masked slot from context on both sides.
- **Objective** — masked cross-entropy across noise levels (a weighted ELBO on the data
  likelihood, à la LLaDA); optional `1/t` weighting toggle.
- **Sampling** — start all-`[MASK]`; each step predict every masked position, commit the
  highest-confidence ones, re-predict the rest. Any order, in parallel.

Everything — matmul, layernorm, softmax, GELU, attention, cross-entropy, Adam, gradient
clipping — is hand-written reverse-mode autograd in `engine.js`. The autograd is
gradient-checked to `< 1e-9`.

### The headline result

The **Decoding Lab** reproduces the central dLLM tension from first principles: at **K=1**
(fully parallel, one shot) tokens are near-independent, so *per-token validity* is ~99%
but *joint coherence* collapses (~13%). Add steps and coherence recovers (~85% by K≈3–6),
because later tokens condition on already-committed ones. Closing that gap at low K is
exactly what CLAD, DAPD and adaptive-remasking schedulers are for.

## Run it

It's a static site — just open `index.html`, or serve the folder:

```bash
python3 -m http.server 8000   # then visit http://localhost:8000
```

No build step needed to *use* it. To regenerate the bundled `index.html` from sources:

```bash
python3 - <<'PY'
tpl=open('index.template.html').read()
open('index.html','w').write(tpl.replace('/*__ENGINE__*/',open('engine.js').read()).replace('/*__APP__*/',open('app.js').read()))
PY
```

## Files

- `index.html` — the deployable single-file app (engine + UI inlined).
- `engine.js` — autograd + bidirectional Transformer + toy grammar (also runs under Node).
- `app.js` — UI, visualizations, and the seven modules.
- `index.template.html` — HTML/CSS shell with `/*__ENGINE__*/` / `/*__APP__*/` slots.

## Notes & honesty

The model learns a small procedurally-generated grammar so training converges in seconds
and generations are legible and *checkable*. The machinery — masked-diffusion objective,
bidirectional attention, confidence-based parallel sampling — is exactly what
billion-parameter dLLMs use. Module 04 drives **one** bidirectional model two ways to
isolate the *schedule*; a true AR model uses a causal mask and can't revise, and a true
dLLM is trained for parallel commit — the qualitative takeaway is identical.

## References

- Nie et al., **LLaDA: Large Language Diffusion Models** (2025).
- Sahoo et al., **Simple and Effective Masked Diffusion Language Models (MDLM)**.
- Inception Labs **Mercury**; Google **Gemini Diffusion**; NVIDIA diffusion **Nemotron** (2026).
- Parallel-decoding line: CLAD, DAPD, and remasking-schedule works (2026).

---

Built autonomously with **Claude Code** as part of the daily-webapp series ·
[github.com/middesurya](https://github.com/middesurya) · MIT License
