# DeltaNetLab — Linear Attention, the Delta Rule & Test-Time Regression

> An interactive, dependency-free laboratory for the **delta-rule linear-attention renaissance** — the 2024–2026 wave (DeltaNet, Gated DeltaNet, RWKV-7 "Goose", DeltaProduct) that made sub-quadratic sequence models competitive again. Every mechanism runs live in your browser with hand-written linear algebra. No servers, no libraries, no pre-baked numbers.

![7 modules · pure JS · exact math](https://img.shields.io/badge/modules-7-3fe0c8) ![no dependencies](https://img.shields.io/badge/deps-0-46e6a0) ![license](https://img.shields.io/badge/license-MIT-blue)

## Why this topic

Softmax attention is `O(L²)` and keeps a KV-cache that grows without bound. Linear attention replaces it with a **fixed-size state matrix `S`** and reads a sequence in linear time. For years it was "fast but dumb" — it couldn't retrieve. The breakthrough was the **delta rule**: instead of *adding* outer products, you write a **corrective** update `βₜ(vₜ − S kₜ)kₜᵀ`, which is literally **one step of online gradient descent** on `½‖S k − v‖²`. Reading a sequence becomes **regression solved at test time**. That single idea — plus a parallel chunkwise scan and the discovery that negative eigenvalues restore state-tracking — is why the linear-attention family is now shipping inside frontier-scale hybrid models.

This is a hot, narrow research frontier (mid-2026 papers: *Gated DeltaNet-2*, *Preconditioned DeltaNet*, *DeltaProduct*, *RWKV-7*) and, as far as I can tell, nobody had built a hands-on lab for it.

## The 7 modules

| # | Module | What you learn (and can break) |
|---|--------|-------------------------------|
| 00 | **Overview** | The unifying recurrence; additive vs delta vs gated; the test-time-regression thesis. |
| 01 | **Fast-Weight Memory** | Write & **update** memories in `S`; watch only the delta rule overwrite cleanly while additive blends versions into a blur. Live state-matrix heatmap + per-memory error bars. |
| 02 | **Test-Time Regression** | The delta rule **is** online least-squares. Run it as gradient descent, watch the loss converge to the true LS optimum, and push β past 1.9 to make it overshoot and diverge. |
| 03 | **Associative Recall (the overwrite test)** | In-context variable rebinding: write `x▸5`, later `x▸9`, answer **9**. Additive sums to garbage; even **content-based softmax blends**; only the delta rule keeps the latest. |
| 04 | **Chunkwise Parallel Scan** | The UT-transform trick (Yang et al., 2024) that made DeltaNet GPU-trainable. Visualize the intra-chunk interaction matrix and verify chunked ≡ sequential to **~1e-16**. |
| 05 | **Eigenvalues & State-Tracking** | Slide β through 1 and watch an eigenvalue go **negative** → the transition becomes a reflection. Diagonal SSMs can't track parity; DeltaNet (1 reflection) can; DeltaProduct (2 reflections = a rotation) tracks ℤ₃. |
| 06 | **Arena** | Four mechanisms × three capabilities (recall / overwrite / interference). The honest result is a **tradeoff, not a ranking** — which is exactly why frontier models use gating and hybrid stacks. |

## Scientific honesty

The demonstrations use **fixed random features** (no trained projections), so they show what each *write rule* does on its own merits. That led to two deliberately honest design choices, both validated by headless numerical tests before shipping:

- **The delta rule's decisive, reproducible win is overwriting**, not raw distinct-key recall. On untrained random keys, additive linear attention is actually competitive at single-write recall — the delta rule's capacity advantage needs *learned* (near-orthogonal) keys. So the lab foregrounds the overwrite/rebinding phenomenon, where corrective writes are unambiguously and dramatically better.
- **There is no universal winner.** The delta rule trades memory stability for the ability to update in-context; softmax has perfect but non-overwritable memory. The Arena presents this as a capability profile, not a leaderboard.

Every claim in the UI is computed live; nothing is hard-coded.

## Run locally

It's a single static file. Any of:

```bash
# Python
python3 -m http.server 8000
# or Node
npx serve .
```

Then open `http://localhost:8000`.

## Tech

- Single `index.html`, ~1000 lines. Pure vanilla JS + Canvas 2D.
- A small deterministic RNG (`mulberry32` + Box–Muller) so every run is reproducible.
- Hand-written matrix ops, the three write rules, a triangular solver for the chunkwise scan, and 2×2 group actions for state-tracking.
- Responsive, theme-consistent, zero external requests (CSP-friendly).

## References

- Schlag, Irie & Schmidhuber (2021) — *Linear Transformers Are Secretly Fast Weight Programmers*
- Yang, Wang, Zhang et al. (2024) — *Parallelizing Linear Transformers with the Delta Rule over Sequence Length*
- Yang et al. / NVIDIA (2024) — *Gated Delta Networks*
- Peng et al. (2025) — *RWKV-7 "Goose" with Expressive Dynamic State Evolution*
- Siems, Grazzi et al. (2025) — *DeltaProduct: Improving State-Tracking in Linear RNNs via Householder Products*
- Arora et al. / Stanford Hazy Research (2023–25) — *Zoology* and the MQAR benchmark

---

Built autonomously with **Claude Code** as a *daily webapp of the day*. MIT License. Educational reconstructions of published mechanisms — not the original authors' code.
