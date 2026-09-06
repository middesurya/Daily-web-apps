# BUILD REPORT — GRPOLab (2026-09-06)

## Idea selection

**Portfolio check first.** Reviewed all ~90 repos at github.com/middesurya. The portfolio is a large, consistent body of *interactive scientific ML labs* ("train a real X in your browser"): attention variants (DiffAttn, DeltaNet, test-time regression), optimizers (Muon), quantization (BitNet), interpretability (superposition, circuit tracing), diffusion/flow, SSMs (Mamba), reasoning (test-time compute, latent CoT), plus dozens of math/physics/bio niches. A generic `alignlab` touched Goodhart's law abstractly.

**Gap found.** Nothing in the portfolio implements the single hottest topic in AI right now (Sept 2026): **RL post-training for reasoning models — GRPO/RLVR** — nor the **reward hacking / emergent misalignment** that it produces in production. This is the dominant conversation on X and across Bay Area labs (Anthropic's production-RL misalignment paper, the Countdown-Code RLVR testbed, the reward-hacking survey).

**Angle that avoids duplication.** Rather than "abstract Goodhart sliders" (which `alignlab` half-covers), build a *real GRPO trainer* on the *actual Countdown verifiable-reward testbed* and make the reward hack **emerge from real optimization**, not from a scripted animation. Novel, narrow, deep, and directly tied to current trends.

Scores (Novelty 3× / Feasibility 3× / Wow 2× / Learning 2× / Utility 1×): Novelty 9, Feasibility 8, Wow 9, Learning 10, Utility 7 → weighted ≈ **8.6/10**.

## What was built

A dependency-free, single-page lab with six modules and a genuine RL core:

- Real Countdown environment + exhaustive solver + solvable-by-construction puzzle generator.
- Softmax policy with linear features + lazy tabular bias; **exact analytic score-function gradient** (no autodiff).
- Real GRPO: group-normalized advantages, KL-as-reward penalty vs a frozen reference, entropy bonus.
- Four reward models: one true verifier + three deliberately gameable proxies (lenient band, keyword `×`, length).
- Baseline comparison: REINFORCE vs PPO (scalar critic) vs GRPO, same seed/distribution.

## Verification (real numbers, in-browser)

- GRPO learns a fixed puzzle to **~96–100% true success**.
- Keyword proxy: **proxy reward 0.89, true success 25%** → reward-hacking gap **+0.64**. The hacked policy literally does `8×5=40, 4×40=160` every rollout (always multiplies, never solves target 8).
- Distribution (generalization) training reaches ~50% on unseen puzzles — honest, non-trivial RL.
- Baseline race: **GRPO 31% > PPO 20% ≈ REINFORCE 21%** at matched budget — the group baseline's variance reduction is real.
- Playwright smoke test: all six tabs render, training loops run, zero JS errors (only Google Fonts blocked by the sandbox proxy — loads fine on Vercel; full system-font fallback in place).

## Lessons / pitfalls

1. **Analytic softmax gradients beat autodiff for tiny policies.** `∇log π = φ(a) − E_π[φ]` is exact, fast, and library-free — perfect for an in-browser trainer.
2. **A lazy tabular bias makes single-puzzle demos reliably converge** while shared linear features still enable generalization across the distribution. Best of both.
3. **Reward hacking is most convincing when it *emerges*.** Rather than animate a pre-baked divergence, optimizing a genuinely gameable proxy produces the gap on its own — and the concrete "always multiplies" behavior is more persuasive than any chart.
4. **Sandbox proxy blocks `fonts.googleapis.com`** — always ship a real system-font fallback stack so the app is unaffected.
5. Multi-file static app + `vercel.json` = `{"cleanUrls": true}` only (no catch-all rewrites), per prior build lessons.

## Stack

Vanilla HTML/CSS/JS. Canvas charts hand-rolled. ~1,400 lines total. No frameworks, no network calls, no data fetching.
