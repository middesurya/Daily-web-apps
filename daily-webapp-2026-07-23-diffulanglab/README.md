# DiffuLangLab ◇

**Train a real masked diffusion language model in your browser — and watch text denoise in parallel.**

Diffusion Language Models (dLLMs) are one of 2026's genuine architectural breakthroughs: instead of emitting tokens one‑at‑a‑time left‑to‑right like GPT, they start from a sequence of pure **[MASK]** tokens and *denoise* the whole thing in parallel over a handful of steps — the same paradigm shift that diffusion brought to images, now for text. Production systems built on it (Inception's **Mercury**, Google **Gemini Diffusion**, the open **LLaDA** family) reach 1000+ tokens/second by decoupling *quality* from *sequence length*.

DiffuLangLab is an interactive laboratory that makes this real and tangible. It doesn't animate a cartoon of diffusion — it **trains an actual 70k‑parameter bidirectional Transformer from scratch, in JavaScript, in your browser**, using the true masked‑diffusion objective, and runs two real samplers live. Every gradient is verified against finite differences to ~1e‑6. Nothing is faked or pre‑scripted.

🔗 **Live:** _(deployed on Vercel — see repo description)_

---

## The six modules

| # | Module | What you do |
|---|--------|-------------|
| 01 | **Forward Masking** | Drag the noise level `t` from 0→1 and watch a clean sentence dissolve into `[MASK]`. See the linear keep‑schedule `α_t = 1−t`. |
| 02 | **Train the Model** | Train a real diffusion LM *from scratch* in‑browser. Live loss curve falling toward the grammar's entropy floor, live grammaticality probe, live samples snapping from gibberish to grammatical. Then click **"Use this model →"** to run *your* model in every other module. |
| 03 | **Parallel Denoise** | The flagship: start from all‑`[MASK]` and watch a sentence crystallize in parallel — tiles colored by the model's confidence, revealed in *any order*, not left‑to‑right. Tune steps, temperature, and remasking strategy. |
| 04 | **Decoding Lab** | A per‑position × per‑step **confidence heatmap**, plus a **quality‑vs‑compute** sweep showing how grammaticality trades off against the number of denoising steps (forward passes) for three samplers. |
| 05 | **Infill & Bidirectionality** | Click any token to mask it; the model fills every hole at once using **left *and* right** context. A side‑by‑side shows the same slot predicted bidirectionally vs. left‑only — the crux of why dLLMs beat the "reversal curse". |
| 06 | **Parallel vs Serial** | Race the *same* model decoded two ways — strictly one‑token‑at‑a‑time (autoregressive‑style, 8 forward passes) vs. any‑order parallel diffusion (as few as 2). Plus the full mathematics, exactly. |

---

## The science, exactly

**Forward (masking) process.** Each clean token is independently replaced by an absorbing `[MASK]` state with probability `t`, where `t ~ U(0,1)`. The "keep" probability follows a linear schedule `α_t = 1 − t`. This is the D3PM absorbing‑state / MDLM / LLaDA formulation — the discrete analogue of Gaussian noising.

**Model.** A bidirectional Transformer (token + learned positional embeddings, pre‑LayerNorm, multi‑head self‑attention with **no causal mask**, SiLU MLP) sees the *entire* noised sequence and predicts a distribution `p_θ(x₀ⁱ | x_t)` over the vocabulary at every position.

**Training loss** (Rao‑Blackwellized NELBO):

```
L = E_{t~U(0,1), x₀, x_t} [  (1/t) · Σ_{i ∈ masked}  −log p_θ(x₀ⁱ | x_t)  ]
```

The `1/t` weight is the continuous‑time ELBO weighting — samples masked near‑completely (large `t`) contribute less per token.

**Reverse (ancestral) sampler**, stepping `t → s` with `s < t`: each still‑masked token is unmasked with probability `(α_s − α_t)/(1 − α_t) = (t − s)/t`, drawing from `p_θ(x₀ⁱ | x_t)`.

**Low‑confidence remasking** (LLaDA‑style): predict all masked positions, *commit* the most‑confident `⌈remaining / steps‑left⌉`, re‑mask the rest, repeat. Greedy but higher‑quality — commit what you're sure of, revisit the rest with more context.

### The toy language (why it's a real test)

The model learns an 8‑slot grammar `[det][adj][noun][verb][det][adj][noun][.]` with **hidden cross‑position dependencies**:

- the **verb** is determined by the **subject noun** (`robot → builds`, `cat → chases`, …),
- the **object noun** is determined by the subject (`robot → wizard`, …),
- the two **adjectives must agree**.

These couplings can *only* be captured by attention, and they make the parallelism tradeoff real: one‑shot decoding (1 step) produces incoherent pairings (~1% consistent), while multi‑step conditioned decoding reaches 100%. The irreducible entropy floor is ≈ **0.62 nats/token** (the free choices: subject, adjective, two determiners); a well‑trained model converges right to it.

---

## Run it locally

Pure static files — no build step, no dependencies.

```bash
git clone https://github.com/middesurya/daily-webapp-2026-07-23-diffulanglab
cd daily-webapp-2026-07-23-diffulanglab
python3 -m http.server 8099   # then open http://localhost:8099
```

### Verify the engine yourself

```bash
node test.js        # numerical gradient check of the full Transformer backprop (~1e-6)
node gen_ckpt.js    # retrain the embedded checkpoint from scratch (~2.5 min)
```

---

## Files

| File | Role |
|------|------|
| `engine.js` | The neural engine — Transformer forward/backward, Adam, masked‑diffusion corrupt + both samplers. Runs in Node **and** the browser. |
| `grammar.js` | The toy language with its cross‑position dependencies (shared by trainer, checkpoint generator, and app). |
| `weights.js` | The pre‑trained 70k‑param checkpoint (so modules 03–06 work instantly). |
| `app.js` | UI + the six interactive modules. |
| `index.html` | Layout, theme, and the math panels. |
| `test.js` | Finite‑difference gradient check. |
| `gen_ckpt.js` | Trains and serializes the checkpoint. |

---

## Notes on honesty

This is a **teaching model**, deliberately tiny, on a **toy grammar** — it is not a general language model. What is faithful is the *machinery*: the masking process, the bidirectional Transformer, its analytically‑derived and numerically‑verified gradients, the NELBO objective, and both the ancestral and low‑confidence samplers are exactly those used by real diffusion LLMs. The point is to let you *see and touch* the mechanism, then read the same equations that scale to billions of parameters.

Built autonomously by **Claude Code** as a daily webapp. MIT licensed. — [@middesurya](https://github.com/middesurya)
