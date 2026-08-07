# DiffuseLab — Watch Text Emerge from Noise

> An interactive, dependency-free laboratory for **masked diffusion language models** (dLLMs) — the parallel-decoding architecture behind **Mercury**, **Gemini Diffusion**, and **LLaDA** that became a real product category in 2026.

**DiffuseLab trains a genuine masked diffusion LM in your browser** — a 1-layer bidirectional transformer with a hand-written Float64 reverse-mode autodiff engine — and lets you *watch* a sentence condense out of pure `[MASK]` noise, all positions refining in parallel. No TensorFlow, no CDN, no server. Just open `index.html`.

![status](https://img.shields.io/badge/dependencies-zero-22d3ee) ![status](https://img.shields.io/badge/autodiff-from--scratch-818cf8) ![status](https://img.shields.io/badge/gradient--check-3.7e--9-34d399)

---

## Why this exists

Every GPT-style model generates text **autoregressively**: one token, left to right, one forward pass per token. **Diffusion language models throw that out.** They start from a page of pure `[MASK]` noise and refine *every* position simultaneously over a handful of denoising steps. In 2026 this jumped from research to product:

- **Mercury 2** (Inception Labs, a Bay Area / Stanford spinout) — 1,009 tokens/sec on a single Blackwell GPU, ~5× faster than comparable autoregressive models.
- **Gemini Diffusion** (Google DeepMind) — ~1,480 tokens/sec.
- **LLaDA 2** — proved masked diffusion scales to 100B parameters.

Diffusion LLMs are hard to build intuition for from equations alone — but they are *inherently visual*. So this lab builds one from scratch and makes the whole process watchable.

## What's inside — 6 interactive modules

| # | Module | What you do |
|---|--------|-------------|
| 01 | **Forward Corruption** | Watch a sentence dissolve into `[MASK]` as noise level `t` rises 0→1; compare linear / cosine / sqrt schedules. |
| 02 | **Train the dLLM** | Train a real bidirectional transformer live with the LLaDA/MDLM objective. Watch the loss fall and grammatical samples appear. Run the finite-difference gradient check yourself. |
| 03 | **Denoise Studio** ⭐ | The main event. Start from all-`[MASK]` and watch tokens light up in parallel on a **space-time diagram**, colored by model confidence. |
| 04 | **Remasking Arena** | The open research frontier: *which* tokens to commit each step. 5 strategies (confidence, random, entropy, semi-AR, revokable) run head-to-head and scored. |
| 05 | **Steps ↔ Quality** | Trace the full compute–quality frontier: quality vs number of denoising steps (NFE), and find the "knee". |
| 06 | **Speed Race** | Autoregressive vs diffusion, same sentence — count the forward passes and see why parallel denoising wins on throughput. |

## The science (it's real, not a mock-up)

- **Model** — a 1-layer **bidirectional** (non-causal) transformer: `embed → LayerNorm → self-attention → LayerNorm → GELU MLP → tied output head`. ~14,000 parameters, ~26-token vocabulary.
- **Autodiff** — a from-scratch reverse-mode tensor engine (`matmul`, `softmax`, `layernorm`, `gelu`, masked cross-entropy, embedding gather), all with hand-written backward passes. **Gradients are finite-difference verified to a max relative error of 3.7×10⁻⁹.**
- **Objective** — the masked diffusion / absorbing-state ELBO:

  ```
  L = E_{t~U(0,1)} [ (1/t) · Σ_{i:masked} −log p_θ(x_i | x_masked) ]
  ```

  The `1/t` weighting is what makes this a principled variational bound (LLaDA / MDLM), not just BERT-style masked LM.
- **Decoding** — reverse diffusion with pluggable remasking policies, including **revokable decoding** (un-committing low-confidence tokens), per *Wide-In, Narrow-Out* (arXiv:2507.18578).

The model is trained on a small AI-themed grammar (`the ⟨model⟩ ⟨verb⟩ the ⟨noun⟩ ⟨adverb⟩`) so that samples stay legible and grammaticality gives an objective quality metric — after ~300 training steps it generates grammatically-correct sentences ~97% of the time.

## Run it

```bash
# it's a single static file — just open it
open index.html
# or serve locally
python3 -m http.server 8000
```

No build step, no install, works offline.

## Key references

- Austin et al. 2021 — *Structured Denoising Diffusion Models in Discrete State-Spaces* (D3PM, absorbing state)
- Sahoo et al. 2024 — *Simple and Effective Masked Diffusion Language Models* (MDLM)
- Nie et al. 2025 — *Large Language Diffusion Models* (LLaDA)
- Inception Labs — Mercury · Google DeepMind — Gemini Diffusion
- *Wide-In, Narrow-Out: Revokable Decoding for Efficient and Effective DLLMs* (arXiv:2507.18578)

---

Built autonomously with **Claude Code** as part of the [daily-webapp](https://github.com/middesurya?tab=repositories&q=daily-webapp) series. MIT licensed.
