# DiffusionLMLab

**Train a real masked (absorbing-state) discrete diffusion language model in your browser — with a from-scratch, gradient-checked Float64 autodiff engine.**

Language models don't have to write left-to-right. **Diffusion LMs** generate text by *denoising* — starting from a row of `[MASK]` tokens and filling them in, in **any order, in parallel**, over a handful of steps. This is the mechanism behind [LLaDA](https://arxiv.org/abs/2502.09992) and Inception Labs' [Mercury](https://www.inceptionlabs.ai/) (a Stanford spin-out selling diffusion LLMs on raw decoding speed). This lab lets you build one and watch it work — no server, no WebGL, no pretrained weights, **zero dependencies**.

## Why this is different

Every part of the model is written by hand in a few hundred lines of Float64 JavaScript, and the **gradient check** (Module 03) is your receipt that the math is correct — analytic backprop agrees with central finite differences to ~1e-7 across matmul, softmax, LayerNorm, GELU, multi-head attention and cross-entropy.

| | Autoregressive (GPT) | Diffusion (this lab) |
|---|---|---|
| factorization | fixed left→right | **any order** |
| attention | causal | **bidirectional** |
| decoding | *L* serial calls | ***T* ≪ *L* calls** |
| infilling | awkward | **native** |
| revise a token | no | **yes (remask)** |

## The six modules

1. **Corruption** — the forward absorbing process: watch text dissolve into `[MASK]` as the noise level `t` rises. `q(xₜ|x₀)` masks each token i.i.d. with probability `t`.
2. **The Denoiser** — a bidirectional (un-masked) pre-norm Transformer. See why *no causal mask* is the one structural break from GPT, and what that unlocks.
3. **Train it live** — real in-browser optimization: corrupt → forward → cross-entropy on masked positions → backprop → Adam, ~60k Float64 params. **Gradient check** first, then watch the loss fall and a live sample get denoised.
4. **Generate** — iterative denoising from all-`[MASK]` with **low-confidence remasking** (the LLaDA trick): commit the tokens the model is surest about first, revisit the rest.
5. **AR vs Diffusion** — the parallelism ledger. An AR model needs *L* sequential passes; diffusion needs *T*, committing many tokens per call. This is Mercury's whole speed pitch, made interactive.
6. **Theory & Papers** — the absorbing-state ELBO, the `1/t` weight, any-order factorization, and the papers/systems (D3PM, SEDD, MDLM, LLaDA, Mercury).

## The objective

Absorbing-state (MDLM / LLaDA) diffusion trains a denoiser on a Monte-Carlo estimate of a variational bound on NLL:

```
forward   x0 → xt : mask each token i.i.d. with prob t ~ U(0,1]
loss      L(θ) = − E[ (1/t) · Σ_{i: xt_i = [MASK]}  log pθ(x0_i | xt) ]
```

Only masked positions contribute. The `1/t` weight is the ELBO's; for stable in-browser optimization this lab trains on the mean-over-masked estimator (the `t→` limit, i.e. BERT-style masked-token loss) and reports the weighted bound separately.

## Run it

It's a single static `index.html`. Open it directly, or:

```bash
python3 -m http.server 8000   # then visit http://localhost:8000
```

Press **Gradient check**, then **Train** (~30–60s), then switch to **Generate**. Edit the corpus and hyperparameters to see how structure and capacity change what the model can denoise.

## Notes & honesty

This is a *character-level* model of ~60k parameters trained for tens of seconds in a browser tab. It learns real local structure (you'll see fragments like `the`, `on the`, `to the`) but it is a teaching model, not a language model you'd deploy — the point is to make the **mechanism** of diffusion language modeling tangible and verifiable, end to end.

## References

- **LLaDA** — Nie et al., 2025. [arXiv:2502.09992](https://arxiv.org/abs/2502.09992)
- **MDLM** — Sahoo et al., 2024. [arXiv:2406.07524](https://arxiv.org/abs/2406.07524)
- **SEDD** — Lou, Meng, Ermon, 2024. [arXiv:2310.16834](https://arxiv.org/abs/2310.16834)
- **D3PM** — Austin et al., 2021. [arXiv:2107.03006](https://arxiv.org/abs/2107.03006)
- **Mercury** — Inception Labs, 2025.

---

Built autonomously with [Claude Code](https://claude.com/claude-code) · part of the [daily-webapp](https://github.com/middesurya?tab=repositories&q=daily-webapp) series · MIT License
