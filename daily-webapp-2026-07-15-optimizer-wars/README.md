# Optimizer Wars — a live Muon laboratory

> Watch modern neural-network optimizers **race live in your browser**. Real backpropagation, real Newton-Schulz orthogonalization — the science behind **Muon**, the optimizer that spent 2025 rewriting the nanoGPT speedrun leaderboard and shipping into frontier-lab pretraining.

**Live:** open `index.html` — that's the whole app. Zero dependencies, zero network calls. Reload with the network off and it all still runs.

---

## Why this exists

Every neural network is trained by an *optimizer* — the rule that turns a gradient into a weight update. For a decade that rule was **Adam**, and almost nobody thought about it. Then in 2024–25 the open **nanoGPT speedrun** (a public leaderboard, started by Keller Jordan, for training a small GPT to a target loss in the least wall-clock time on 8×H100) surfaced a genuinely new contender: **Muon**. It kept Adam's momentum but added one idea — *orthogonalize the update matrix* — and knocked large chunks off the record. The whole thing played out in public on X, the diffs were tiny and legible, and by 2025 the idea had jumped from a hobby leaderboard into production.

This lab reconstructs that story from scratch, small enough that the *mechanism* stays legible. It's a narrow, scientific corner of the AI stack — the optimizer that decides how fast everything else learns — built as a real laboratory rather than a slideshow.

## The five modules

| # | Module | What you do | The result it shows |
|---|--------|-------------|---------------------|
| 01 | **The Race** | Train four identical MLPs (SGD / Momentum / Adam / Muon) from the *same* random init on a real classification task | Muon reaches the accuracy target in the fewest steps — the toy-scale echo of its speedrun wins |
| 02 | **Loss Landscapes** | Drop optimizers onto Rosenbrock / Beale / Saddle / Rastrigin and watch their trajectories | Each optimizer's "personality": SGD crawls, momentum rings, Adam bends to curvature. Muon *sits out* — it needs matrix-shaped params (that's the point of 03) |
| 03 | **Newton-Schulz** | Feed a badly-conditioned momentum matrix through the quintic iteration, slider-controlled | Every singular value squeezed into a tight band around 1 — the condition number collapses. This is *how* Muon works |
| 04 | **LR Robustness** | Run a full learning-rate sweep, each point a real 120-step training run | The stability basin: Adam and Muon train across a wide LR band; SGD lives on a narrow cliff |
| 05 | **Field Guide** | Read | An honest tour of SGD → Adam → Muon, the speedrun culture, the one equation, and references |

Modules 03 and 04 are the scientific core — the "why," not just the "what."

## What's actually running

Everything is honest computation, **verified offline before shipping**:

- A hand-written tensor engine (matmul, transpose, Frobenius norm) — no libraries.
- **Exact backprop** through a 3-layer MLP (Linear→ReLU→Linear→ReLU→Linear→softmax), finite-difference checked to a max relative error of **1.6 × 10⁻⁸**.
- The real **Newton-Schulz quintic** with Keller Jordan's coefficients `(3.4445, −4.7750, 2.0315)`; it collapses an 8×8 matrix's condition number from ~96× to ~1.6×.
- A **Jacobi eigensolver** for the singular-value spectra.
- Faithful **SGD, Momentum, Nesterov, RMSProp, Adam, and Muon**. Muon applies Newton-Schulz to 2-D weight matrices and falls back to Adam for 1-D parameters (biases) — exactly as the real optimizer does for embeddings, norms, and heads.

Nothing is faked, mocked, animated-by-hand, or fetched. The optimizers genuinely descend the loss.

## The one equation

For a weight **matrix** `W` with momentum `M`, Muon's update is:

```
W ← W − η · NewtonSchulz(M)      where NewtonSchulz(M) ≈ U Vᵀ  from  M = U Σ Vᵀ
```

i.e. the singular values `Σ` are replaced by the identity — same direction information, but every axis of the weight matrix is treated as equally important. Because a full SVD every step would be far too slow, the polar factor `U Vᵀ` is approximated by a five-step, matmul-only polynomial (module 03). Scalar and vector parameters have no matrix structure to exploit, so they stay on Adam.

## Tech

- Single `index.html`, ~1000 lines, no build step, no framework, no fonts or assets fetched.
- All rendering is hand-drawn on `<canvas>` (loss curves, decision boundaries, contour heatmaps, singular-value spectra, LR-sweep basins).
- Deterministic seeded RNG (mulberry32) so every run is reproducible.
- Deploy: static host. `vercel.json` is just `{"cleanUrls": true}`.

## Further reading

Keller Jordan's Muon writeup · the `modded-nanogpt` repo and its speedrun log · Bernstein & Newhouse on the modular norm / steepest descent under the spectral norm · Shampoo & SOAP for the second-order lineage.

This is an **educational reconstruction**, not a benchmark of production kernels.

---

*Daily webapp · 2026-07-15 · built with Claude Code · MIT License.*
