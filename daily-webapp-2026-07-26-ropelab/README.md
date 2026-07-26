# RoPELab — Rotary Position Embeddings & Long-Context Extrapolation Laboratory

> Attention forgets *where*. RoPE teaches it — until the context runs out.
> An interactive, zero-dependency lab that computes **real** RoPE math live in your browser.

**Live demo:** _(deployed via Vercel — see the repo's About link)_
**Built:** 2026-07-26 · a [Daily Webapp](https://github.com/middesurya?tab=repositories&q=daily-webapp) · MIT

---

## Why this exists

Self-attention is permutation-invariant — shuffle the tokens and the math is identical.
**Rotary Position Embeddings (RoPE)** fix this by *rotating* each query and key by an angle
proportional to its position, so a dot product silently encodes **relative** distance. RoPE
powers Llama, Mistral, Qwen, DeepSeek and nearly every open model.

But rotate past the length a model was trained on and attention shatters. In the July 2026
long-context race — Anthropic's Gated Linear Recurrences matching quality at 100k+ tokens with
~60% less memory, everyone pushing windows past a million — the cheapest path to a longer window
usually isn't retraining. It's **remapping the rotations**: Position Interpolation, NTK-aware
scaling, and YaRN. This lab makes all of that tangible and *computed*, not hand-wavy.

Every curve, dial, spectrum and heatmap is derived from the actual equations at interaction time.
There is **no bundled data and no network call**.

## The six modules

| # | Module | What you can actually do |
|---|--------|--------------------------|
| 1 | **Rotation** | Watch a query vector's d/2 frequency dials spin as you drag the token position — fast dials wrap many turns, slow dials barely nudge. |
| 2 | **Spectrum** | The `base^(-2i/d)` frequency comb. See which dimensions have wavelengths longer than the training context (and never complete a cycle). |
| 3 | **Decay** | Real averaged attention logits `q·k` vs relative distance for RoPE, compared against NoPE and ALiBi. Re-roll the random vectors. |
| 4 | **The Cliff** | Trained-arc coverage vs position. The signature drop right at `m = L` when you extrapolate. |
| 5 | **PI · NTK · YaRN** | Flip between the three extension methods and see the effective wavelength comb, the stability recovery, and the local-detail cost each one pays. |
| 6 | **Side-by-side** | A 2D coverage map over a causal attention triangle at an extended length — `None` goes dark in the long-range corner; the extension methods fill it back in. |

## The math (all in `index.html`, ~120 lines of it)

```
invΘ_i = base^(−2i/d)                    # inverse frequency per dimension pair i
rotate: pair (2i, 2i+1) by angle m·Θ_i    # position m -> rotation
q·k   = Σ_i q_iᵀ R(m−n) k_i               # depends only on the relative gap m−n
```

**Context-extension remaps** (`extendFreqs`):

- **Position Interpolation** (Chen et al. 2023): divide every angle by the scale `s`. Perfect stability, but stretches the shortest wavelength by `s×` — crushing local resolution.
- **NTK-aware** (bloc97): raise the base to `base · s^(d/(d−2))`. High-frequency (local) dims barely move; low-frequency dims stretch to cover the new length.
- **YaRN** (Peng et al. 2023): NTK-by-parts — keep short-wavelength dims, fully interpolate long ones, ramp between — plus a `1/(0.1·ln s + 1)` softmax temperature.

### An honest modeling note

Exact RoPE dot-products are *translation-invariant*, so a raw attention heatmap **cannot** show
absolute-position breakage without faking it — the real failure lives in a network's *learned*
weights. Rather than fabricate it, this lab proxies extrapolation health with a defensible
**trained-arc coverage** metric: a dimension is in-distribution at a given gap if it either
completed a full rotation during training (periodic-safe) or its test-time angle still lies inside
the arc the model actually saw. That metric drives Modules 4–6 and produces exactly the published
trade-offs (PI → full coverage at the cost of local detail; NTK → preserves local detail; YaRN →
both).

## Run it

It's a single static file. Any static server works:

```bash
npx serve .        # or: python3 -m http.server
# then open the printed URL
```

## Tech

Vanilla HTML + Canvas 2D + a seeded Mulberry32 RNG for reproducible plots. No frameworks, no
build step, no dependencies. Keyboard: **← / →** move between modules.

## License

MIT © 2026 Surya Midde. Part of the daily open-source webapp series at
[github.com/middesurya](https://github.com/middesurya).
