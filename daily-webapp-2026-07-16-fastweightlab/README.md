# FastWeightLab — Delta-Rule Fast-Weight Programming & Associative Memory

> An interactive laboratory for the idea quietly powering modern sub-quadratic sequence models: **the recurrent state is a `d×d` associative memory, and every token writes a key→value association into it with one step of online learning.** From Hebb (1949) to NVIDIA's **Gated DeltaNet-2** (2026).

**Live:** open `index.html` — zero dependencies, zero network calls, everything runs in your browser.

![FastWeightLab](https://img.shields.io/badge/deps-0-37e0c8) ![license](https://img.shields.io/badge/license-MIT-7c8bff)

## Why this exists

In 2020–2026 a single insight reorganized efficient-attention research: **linear attention, DeltaNet, Mamba, Titans, and Gated DeltaNet-2 are all *fast-weight programmers***. Their state is a matrix memory; reading is a matrix–vector product `v̂ = W·k`; writing is *one online gradient step of a local regression loss*. This lab makes that tangible — you can watch a memory matrix self-correct, hit its capacity cliff, and forget the wrong things.

Trending right now on X and in Bay-Area labs: NVIDIA's **Gated DeltaNet-2** (May 2026, *"Decoupling Erase and Write in Linear Attention"*), which topped RULER long-context retrieval. The final tab reconstructs its core idea.

## The eight modules

| # | Tab | What you can do |
|---|-----|-----------------|
| 1 | **Overview** | The big idea + a 34-year timeline (Hebb → Hopfield → Schmidhuber fast weights → Linear Transformers → DeltaNet → Titans → Gated DeltaNet-2). |
| 2 | **Memory** | Write N key→value pairs into a live `d×d` matrix, view it as a heatmap, probe any stored pair (retrieved vs true value), watch recall change with the rule. |
| 3 | **Write Rules** | Stream tokens into three memories at once — Hebbian vs Delta vs Gated Δ — and watch recall diverge in real time. |
| 4 | **Regression** | See that the delta update *is* one SGD step on ½‖v−Wk‖². Break it with too-large β; fix it with momentum (the Titans trick). |
| 5 | **Capacity** | Sweep #pairs vs recall. The delta rule (converged) realizes the full ≈d ceiling then cliffs; Hebbian never gets close. |
| 6 | **Haystack** | Needle-in-a-haystack retrieval over a long noisy sequence with a forget gate — the RULER intuition in miniature. |
| 7 | **Decouple** | Gated DeltaNet-2's channel-wise **erase** gate (key side) vs **write** gate (value side): keep persistent facts, overwrite noise. |
| 8 | **Math & Refs** | Every write rule as one recurrence, a unification table across models, and primary references. |

## The one recurrence behind everything

```
read:   oₜ = Sₜ · qₜ
write:  Sₜ = Sₜ₋₁ + βₜ (vₜ − Sₜ₋₁kₜ) kₜᵀ        # delta rule
           = Sₜ₋₁(I − βₜ kₜkₜᵀ) + βₜ vₜkₜᵀ         # erase-then-write
gated:  Sₜ = αₜ Sₜ₋₁(I − βₜ kₜkₜᵀ) + βₜ vₜkₜᵀ     # Gated DeltaNet
GDN-2:  Sₜ = diag(eₜ) Sₜ₋₁(I − βₜ kₜkₜᵀ) + diag(wₜ) vₜkₜᵀ   # decoupled erase/write, 2026
```

Linear attention is the same thing with `βₜ = 1` and no error-correction term (`Sₜ = Sₜ₋₁ + vₜkₜᵀ`, pure Hebbian).

## Tech

Single self-contained `index.html`. Vanilla JS + Canvas 2D. A seeded PRNG (mulberry32) makes every panel reproducible. Small dense linear algebra on `Float64Array` matrices. No build step, no fetch, no external assets.

## Run locally

```bash
# just open it
open index.html            # macOS
xdg-open index.html        # Linux
# or serve statically
python3 -m http.server 8000
```

## References

- Schmidhuber (1992), *Learning to control fast-weight memories*
- Katharopoulos et al. (2020), *Transformers are RNNs* — [arXiv:2006.16236](https://arxiv.org/abs/2006.16236)
- Schlag, Irie, Schmidhuber (2021), *Linear Transformers Are Secretly Fast Weight Programmers* — [arXiv:2102.11174](https://arxiv.org/abs/2102.11174)
- Yang et al. (2024), *Parallelizing Linear Transformers with the Delta Rule* (DeltaNet); *Gated DeltaNet* (2025)
- Behrouz et al. (2025), *Titans / ATLAS: Learning to Memorize at Test Time* — [arXiv:2505.23735](https://arxiv.org/abs/2505.23735)
- Wang et al. (2025), *Test-time regression: a unifying framework* — [arXiv:2501.12352](https://arxiv.org/abs/2501.12352)
- NVIDIA (2026), *Gated DeltaNet-2: Decoupling Erase and Write in Linear Attention* — [arXiv:2605.22791](https://arxiv.org/abs/2605.22791)

> Educational reconstruction — equations simplified for interactivity. Part of the [daily-webapp](https://github.com/middesurya) series. MIT licensed.
