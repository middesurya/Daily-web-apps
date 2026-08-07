# SPEC — DiffuseLab

**Build date:** 2026-08-07
**One-liner:** Train a real masked diffusion language model in the browser and watch text denoise from pure `[MASK]` noise in parallel.

## Idea selection

Discovery scan (X, Hacker News, arXiv/HF trending, general AI-trend press) surfaced **diffusion language models (dLLMs)** as one of the defining AI trends of 2026 — Mercury 2 (Inception Labs, Bay Area), Gemini Diffusion (Google DeepMind), LLaDA 2, Dream 7B — all pushing 1,000+ tokens/sec via parallel iterative denoising instead of autoregressive next-token prediction.

**Profile de-duplication check:** the author's ~40 prior `daily-webapp-*` "Labs" cover autoregressive transformers, differential/free transformers, Mamba/SSM, speculative decoding, KAN, Hopfield, mechinterp, muon, continuous thought machines, world models, etc. — but **nothing on diffusion language models / parallel decoding**. Confirmed novel for the portfolio.

### Scoring (Novelty×3, Feasibility×3, Wow×2, Learning×2, Utility×1)

| Criterion | Score /5 | Note |
|---|---|---|
| Novelty | 5 | Hottest 2026 architecture trend; uncovered in portfolio |
| Feasibility | 4 | Bidirectional transformer + masked-diffusion objective is trainable in-browser |
| Wow | 5 | Watching text condense from noise in parallel is genuinely striking |
| Learning | 5 | Teaches diffusion ELBO, remasking policies, NFE/quality frontier |
| Utility | 3 | Educational tool + intuition builder for a live research area |

**Weighted total: 65/75** — selected.

## Scope

- **Zero dependencies**, single `index.html`, offline-capable.
- A genuine (not faked) masked diffusion LM: from-scratch reverse-mode autodiff, gradient-checked.
- Six modules: Corruption, Train, Denoise Studio (star), Remasking Arena, Steps↔Quality frontier, Speed Race.

## Technical design

- **Autodiff:** tensor nodes (`Float64Array` data + grad + backward closure), tape-based reverse mode. Ops: matmul, matmulNT (tied embeddings), addBias, addEl, scale, gelu, softmaxRows, layernorm, embed (gather), masked cross-entropy (direct grad seed).
- **Model:** `embed + positional → LN → 1-head self-attention (non-causal) → residual → LN → GELU MLP → residual → tied head`. d=40, dff=80, V≈26, L=6, ~14k params, Adam.
- **Training objective:** masked-diffusion ELBO with `1/t` weighting (LLaDA/MDLM), random per-token masking at level `t~U(0.15,1)`.
- **Corpus:** templated AI-themed grammar → objective grammaticality metric.
- **Decoding:** reverse diffusion; strategies = confidence, random, entropy, semi-AR (block), revokable.

## Success criteria

- [x] Gradient check < 1e-6 (achieved 3.7e-9)
- [x] Trains in seconds; samples ≥90% grammatical after warm-up (achieved ~97%)
- [x] Denoise space-time diagram animates parallel unmasking with confidence heatmap
- [x] All 6 modules interactive, 0 console errors
- [x] Validated headless (Playwright) + JS syntax checked
