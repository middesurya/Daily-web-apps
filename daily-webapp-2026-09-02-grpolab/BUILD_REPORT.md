# Build Report — GRPO Lab (2026-09-02)

## Idea selection

Scanned the existing `github.com/middesurya` profile first (28 prior `daily-webapp-*` builds). Every one is a "train a real model in your browser" science lab: mechanistic interpretability, delta rule / linear attention, differential transformer, CTM, TRM, grokking, energy-based transformers, MeanFlow, Muon, BitNet, circuit tracing, latent reasoning, diffusion LMs, KANs, world models, TTT, Gaussian splatting, and more — all architectures/optimizers/representation science.

**The conspicuous gap: reinforcement learning.** Not a single RL lab. Meanwhile the hottest Bay-Area / X AI topic of 2025–26 — the DeepSeek-R1 "reasoning" wave — is built on **RL from Verifiable Rewards (RLVR)** and its core algorithm **GRPO**. High novelty relative to the corpus, maximally on-trend, narrow and well-defined, and it fits the profile's "real training, no deps, single file" ethos. Selected.

## What shipped

A single `index.html` (zero dependencies) with a 6-module curriculum around a real GRPO trainer on a verifiable "reach-the-target" MDP:

- **Real engine**: 2-layer MLP policy, seeded categorical sampling, PPO-clipped surrogate on group-relative advantage, analytic KL-to-reference, optional entropy bonus, manual backprop. Gradient *ascent*, one clipped update/iteration.
- **Modules**: Primer · Verifier (reward shaping playground) · Sparse→Collapse · GRPO Core (live knobs + training curves + live group visualization) · Emergence (length rise-then-fall) · Failure Modes (hacking / exploration wall / KL over-constraint, each with a fix slider).

## Verified results (offline + in-browser, same shipping engine)

- Shaped reward: 11% → ~100% success; entropy 1.67 → 0.05; KL rises as policy leaves random init.
- Binary reward: collapses to ~10% success, entropy ~0.02, P(STOP-first) 100%.
- Emergence: length 1.4 → peak 5.2 → 4.2 while success → 98%.
- Reward hacking: graded ~1.5 vs true success ~25%; fix → ~96%.
- KL over-constraint: β=0.3 pins to random ref (46%); loosen → 97%.

## Key build lessons (new)

1. **Canvas height feedback loop.** `setupCanvas` wrote `canvas.height` (the attribute) while the chart helper *read* `getAttribute("height")` back as the intended CSS height — each redraw doubled the buffer until the canvas rendered as a giant blank/broken box. Fix: store the intended CSS height once in `dataset.h` and never read it back from the mutated attribute. Caught only by a real-browser screenshot, not by syntax checks or headless engine tests.
2. **Don't fake a phenomenon that the toy doesn't exhibit.** Entropy collapse and KL "runaway" don't hurt *final* success under a strong dense reward, and KL to a *random* reference is necessarily large for any competent policy. Rather than script a fake curve, the failure-modes module was re-grounded on pathologies the system genuinely shows (reward hacking, the sparse-reward exploration wall, and KL *over*-constraint). Honesty over drama.
3. **Emergent length growth needs a terse prior.** A randomly-initialized policy already samples long trajectories, so "learning to think longer" only appears if you first bias the policy toward brief outputs (a `stopBias` on the STOP logit, mimicking a base model that answers tersely). Then RL visibly grows length before compressing it.
4. **Verify the algorithm offline before building UI.** Prototyped GRPO in node and swept hyperparameters until it reliably converged; only then wrapped the verified numbers in UI. Avoided debugging RL dynamics through a DOM.

## Validation

- `new Function(script)` syntax check ✓
- Headless node runs of the shipping `Trainer` for all reward regimes ✓
- Playwright real-browser smoke test across all 6 modules: charts render, stats update, **zero console/page errors** ✓
