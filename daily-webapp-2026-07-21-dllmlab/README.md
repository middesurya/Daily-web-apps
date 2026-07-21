# dLLMLab — Discrete Diffusion Language Model Laboratory

**Train a real masked *diffusion* language model in your browser and watch it write text the way [LLaDA](https://arxiv.org/abs/2502.09992), [Mercury](https://www.inceptionlabs.ai/) and Gemini Diffusion do — all at once, from noise, in parallel — with zero dependencies.**

Autoregressive LLMs (GPT, Llama, Claude) emit one token at a time, left to right. The frontier alternative of 2026 is the **diffusion LLM (dLLM)**: it starts from a sequence of pure `▒` masks and *denoises* the whole thing in parallel, committing the tokens it is most confident about first and refining the rest over a handful of steps. That's how Gemini Diffusion hits ~1,400 tokens/sec and Mercury Coder claims 5–10× the throughput of comparable autoregressive models.

This lab is a **working, from-scratch miniature** of that idea. Everything — a reverse-mode tensor autodiff engine, a bidirectional transformer, the masked-diffusion training loop, and confidence-based parallel decoding — is hand-written JavaScript running entirely on your device. Nothing is faked, nothing is pre-baked: you press **Train**, ~850 gradient steps run live (~50 s), and then you generate.

🔗 **Live:** deployed on Vercel &nbsp;·&nbsp; 🧑‍🔬 Part of the [Daily Webapp](https://github.com/middesurya) series.

---

## The six modules

| # | Module | What you do |
|---|--------|-------------|
| **01** | **The Denoiser** | Train the model live (watch the loss fall to its entropy floor), then denoise sentences out of pure noise. The reveal order is **confidence-ordered**, not left-to-right. |
| **02** | **Forward Process** | The absorbing-state corruption `q(xₜ\|x₀)`: drag the noise level `t` and watch tokens jump to the `▒` mask state. This is the discrete analogue of adding Gaussian noise to an image. |
| **03** | **Parallel Decoding** | Race **parallel** (confidence-threshold) vs **sequential** (one-per-pass) decoding on the same model. See the forward-pass (NFE) count drop — the exact axis Fast-dLLM & LLaDA-2 optimize. |
| **04** | **Infilling** | Pin any tokens, mask the rest, and let the bidirectional model fill the holes — native fill-in-the-middle that autoregressive models can't do without special training. |
| **05** | **Schedules** | Sweep denoising-steps and temperature and watch the **quality–diversity frontier** move, measured live on the model you trained. |
| **06** | **Theory** | The masked-denoising objective, the reverse process, an AR-vs-diffusion table, and a map to LLaDA / Mercury / Gemini Diffusion / Fast-dLLM / D3PM / MDLM. |

---

## What's actually under the hood

No TensorFlow.js, no WASM, no pretrained weights. ~600 lines of plain JS:

- **`engine.js`** — a compact **reverse-mode autodiff** over 2D `Float64` matrices (`matmul`, `layernorm`, `softmax`, `gelu`, embedding gather, masked cross-entropy), a **bidirectional transformer** (token + positional embeddings, multi-block pre-LN attention + MLP, no causal mask), an **Adam** optimizer, the **masked-diffusion training step** (absorbing-state / LLaDA objective), and **confidence-based diffusion sampling** with temperature.
- **`lang.js`** — the toy language the model learns: 6-slot structured sentences (`ART ADJ NOUN VERB ART NOUN`) over a 31-token vocabulary, e.g. *"the clever dragon summoned a wizard."*

### Is the autodiff correct?

Yes — and it's checked. `gradcheck.js` compares every analytic gradient against central finite differences across all 17 parameter groups; max relative error is ~1e-6–1e-9.

```bash
node gradcheck.js      # verify the autodiff matches finite differences
node train-verify.js   # reproduce the app's exact model offline (~50s) and check it
```

`train-verify.js` reproduces the **exact** model the web app trains (same seed → same weights, since the RNG is a deterministic integer generator) and confirms: **100 % grammatical @ temp 0.5, 99.7 % @ 0.7, ~97 % unique samples, 100 % infill slot-validity.**

## How the model learns (the objective)

Sample a clean sentence `x₀`, a random mask ratio `t ∼ U(0.15, 1]`, mask each token independently with probability `t` to get `xₜ`, and train the network to predict the originals at the masked positions:

```
ℒ = 𝔼[ Σ_{i ∈ masked}  −log p_θ( x₀⁽ⁱ⁾ | xₜ ) ]
```

Attention is **bidirectional** (no causal mask), so every position conditions on the whole rest of the sequence. Generation inverts this: start fully masked, and each step un-mask the highest-confidence positions until nothing is masked.

## An honest note on scale

This is a *small* model on a *deliberately simple* language, so the science stays visible and training finishes in under a minute. The toy grammar is random **within** each slot, which is a worst case for parallel decoding (there's little to be confident about) — real language is far more predictable token-to-token, which is exactly why production dLLMs get their big speedups. The mechanism, the math, and the training are the real thing; only the scale is small.

## Build & run

It's a single static file — open `index.html`, or serve the folder. To rebuild `index.html` from the modular source (`_head.html`, `engine.js`, `lang.js`, `_body.html`, `_app.js`):

```bash
./build.sh   # concatenates + validates every inlined <script> block
```

## Further reading

- **LLaDA** — Large Language Diffusion with mAsking (Nie et al., 2025)
- **Mercury** — Inception Labs' commercial-scale diffusion LLM
- **Fast-dLLM** — KV-caching + confidence-aware parallel decoding (NVIDIA, 2025)
- **D3PM / MDLM / RADD** — the discrete-diffusion theory lineage this lab implements

## License

MIT © 2026 Surya Midde
