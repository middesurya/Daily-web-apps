# Build Report — GRPOLab (2026-09-01)

## Idea discovery & selection

**Trend scanned:** the 2026 AI discourse on X and among Bay Area labs. The dominant,
still-accelerating theme is **reinforcement learning for reasoning** — GRPO (DeepSeek),
RLVR, and the critic-free-optimization family. "Reasoning" grew 4.6× in paper volume in
2025; GRPO/RLVR became *the* recipe after DeepSeek-R1-Zero showed reasoning emerging from
verifiable rewards with no SFT.

**Novelty check against the existing portfolio (~103 repos):** the profile is a deep catalog
of in-browser ML/science labs — attention variants (DeltaNet, Differential Transformer, MLA-
adjacent), world models (JEPA), diffusion LMs, mechanistic interpretability, geometry/physics-
ML, alignment (reward hacking touched in `alignlab`), optimizers (Muon), quantization (BitNet),
and more. **No repo covers RL-for-reasoning / GRPO / RLVR as a trainable system.** This is a
genuinely open, narrow, on-trend niche — selected.

**Scoring:** Novelty ★★★ (fresh niche), Feasibility ★★★ (real training is tractable with a
tiny policy + exact gradients), Wow ★★★ (reproduces the R1-Zero emergence curve live),
Learning value ★★★ (six angles on one algorithm), Utility ★★ (education/intuition).

## What was built

A single-page, dependency-free lab (`index.html` + `grpo.js`) with a from-scratch MLP policy,
hand-derived score-function gradients, and six interactive modules (Arena, Advantage
Microscope, Algorithm Lab, Reward Hacking Bay, KL/Entropy phase diagram, Theory). The core
task **AdaptiveThink** abstracts test-time-compute allocation into a verifiable-reward RL
problem a small policy can solve in seconds while showing the real emergent behavior.

## Engineering log — bugs caught by testing (not by eye)

1. **`zeroGrad` matrix clobber.** The return object literal overwrote the `W2` weight-gradient
   matrix (array-of-arrays) with a flat zero array, so *every* gradient accumulation was
   silently broken. Caught by a standalone bandit test (`P(best action)` was `NaN`). Fixed by
   building `b1`/`b2` explicitly and returning shorthand keys. **Lesson: validate the gradient
   on a trivial bandit before trusting the task.**
2. **Sparse-reward exploration collapse.** With exact-match correctness (`thinks === N`) the
   reward was too sparse; the policy fell into the "answer immediately" local optimum
   (accuracy 0%). Redesigned correctness to `thinks ≥ N` (think *enough*) so the per-step cost
   trims length back to exactly N — a broad, learnable basin that still yields adaptive length.
3. **Format-bonus reward hacking in the Arena.** An *unconditional* format bonus + step cost
   created an immediate-answer attractor that collapsed GRPO. Fixed by making the format bonus
   **conditional on correctness** in RLVR/Arena mode (real RLVR only credits format on correct
   answers); kept the unconditional, hackable version exclusively for Module 04.
4. **Post-convergence GRPO collapse.** After reaching ~100%, GRPO crashed to 0% on several
   seeds: a succeeded group's reward spread is pure KL/sampling noise, which the z-score
   normalizes to full scale. Fixed with a reward-scale **std floor (0.4)** + **advantage clip
   (±3)** — standard GRPO stabilization. Verified stable across 5 seeds.
5. **Misleading variance metric.** Raw gradient variance made GRPO look *worse* than REINFORCE
   (a scale artifact of z-scoring). Replaced with a **scale-invariant noise ÷ signal** metric,
   which recovers the correct textbook ordering (REINFORCE ≈ 115 → baselines ≈ 62 → GRPO ≈ 55).

## Verification

- `node --check` on `grpo.js` (syntax).
- Standalone numerical harness: bandit gradient-direction test (P→1.0); AdaptiveThink learning
  across 5 seeds; per-N length tracking (1.1→5.1 THINKs); hidden-N over-thinking; reward-hack
  collapse to 0% true accuracy; all five estimators NaN-free.
- **Playwright end-to-end** against a local static server: page loads, all six tabs render,
  live training updates stats, phase diagram computes, tables populate, **zero page/JS console
  errors** (only the browser's automatic favicon request, since resolved with an inline SVG
  favicon).

## Files

`index.html` · `grpo.js` · `vercel.json` (`{ "cleanUrls": true }`) · `README.md` · `SPEC.md` ·
`BUILD_REPORT.md` · `LICENSE` (MIT).

## Possible next iterations

- A token-level variant with a real (tiny) vocabulary and a Countdown-style verifier.
- Add PPO (with a learned critic) as a sixth curve in the Algorithm Lab to contrast critic vs.
  group baseline directly.
- Curriculum/annealed compute-cost to show length growing *then* self-trimming.
