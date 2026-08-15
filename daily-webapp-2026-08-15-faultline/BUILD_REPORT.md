# Build Report — FaultLine (2026-08-15)

## Idea selection

Surveyed the full `github.com/middesurya` portfolio (~60 daily webapps) before choosing. The portfolio is dominated by **architecture labs** — "train a real *[paper architecture]* in your browser" (Mamba, DeltaNet, Differential Transformer, Free Transformer, KAN, Liquid NN, Muon, BitNet, Continuous Thought Machine, mechanistic-interp labs, etc.). To honor the "don't build similar projects / narrower niche / out-of-the-box" brief, I deliberately picked a topic in an **orthogonal quadrant**: not a new architecture, but the **reliability / evaluation-science of reasoning** — a genuinely fresh, trending, and completely uncovered niche.

Grounded in current (Aug 2026) sources:
- Surface-Form Brittleness Under Paraphrase Stress Tests — arXiv:2510.08616
- BrittleBench: Quantifying LLM Robustness via Prompt Sensitivity — arXiv:2603.13285
- Finding the Cracks: Paraphrastic Probing & Consistency Verification — arXiv:2602.11361
- Understanding Reasoning Collapse in LLM Agent RL — ICML 2026
- DeepMind "LLMs can't jump" (abductive reasoning limits) — ICML 2026

This ties directly to the X / Bay-Area AI conversation on whether reasoning models are actually *reasoning*.

## Science verified before building

Rather than script numbers, I prototyped every module's core in Node against the same autodiff engine that ships, and only built the UI once the phenomenon reproduced:

1. **Shortcut reliance (M1).** ρ=1.0 → identity 1.00, cue-removed 0.50, cue-flipped 0.00; robust across capacities. ρ<1 → model prefers genuine content. ρ is the interactive knob.
2. **Robustness training (M6).** Paraphrase augmentation at ρ=1.0 closes every fault-line condition to ~1.00.
3. **Template collapse (M3).** Entropy bonus β sweeps H(r) → log(M) while I(r;x) → 0 with accuracy held at 1.00 — smooth, meaningful slider; also collapses over training time.
4. **Tokenization (M4).** Non-injective magnitude bucketing: measured accuracy tracks `1 − ½·(g−1)/15` to ±0.005 for g ∈ {1,2,4,8,16}.
5. **Self-consistency (M5).** The naive "voting fixes it" story is *false* in a bimodal shortcut/content task; the honest, verified story is Condorcet — a grounded-but-uncertain model (small, brief, temperature-sampled) climbs ~61→81% with K while a shortcut model stays at chance. Reworked the module to tell the true story.

## Validation

- `new Function(script)` syntax check on the embedded JS.
- Headless Chromium (Playwright) smoke test drives all six modules to completion: **zero console errors**; numbers match the offline predictions (M2 headline 100% / consistent-correct ~3–5%; M3 I=0.000; M4 measured=ceiling; M5 grounded climbs / shortcut flat; M6 verdict renders).
- M3 default β retuned to 0.035 so the first run reliably shows collapse (I=0.000 across repeated runs).

## Pitfalls hit & fixed

- **Mean-pooling embeddings is symmetric** → the comparison `X>Y` was unlearnable, so augmentation had no content to fall back on. Switched to position-aware gather+concat.
- **"Reorder" is not a semantics-preserving paraphrase** for an ordered comparison. Replaced with a genuine **converse** operator (swap operands + flip relation → same truth value).
- **Self-consistency doesn't recover a shortcut model** — refused to fake a green curve; rebuilt M5 around the real Condorcet mechanism with stochastic sampling.

## Stack

Single self-contained `index.html`, `~150`-line pure-JS reverse-mode autodiff, no dependencies, `vercel.json` = `{"cleanUrls": true}`.
