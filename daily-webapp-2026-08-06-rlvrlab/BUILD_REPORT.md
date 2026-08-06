# Build Report — RLVRLab (2026-08-06)

## Idea selection

Reviewed the existing ~80 `daily-webapp-*` repos on github.com/middesurya first. The portfolio is
dense with in-browser interactive ML/science "labs" (mechanistic interpretability, SAEs, circuit
tracing, grokking, Muon, diffusion LMs, BitNet, JEPA, flow matching, world models, alignment/RLHF,
etc.). To honor the "be innovative, narrow niche, do not duplicate" brief while staying in the proven
house style, I picked a topic that is **the hottest current Bay Area / X AI story and is genuinely
absent** from the existing labs:

**RLVR — Reinforcement Learning from Verifiable Rewards (GRPO)**, the engine behind DeepSeek-R1-Zero,
the o-series, and Berkeley's TinyZero. The closest existing repo (`alignlab`) covers RLHF / reward
*models* / reward hacking from human feedback — deliberately the opposite of *verifiable* rewards.
No existing lab trains a policy with GRPO on a verifiable task. Confirmed the gap before building.

Scored highest on Novelty (uncovered, on-trend), Wow (a from-scratch net that visibly learns to
reason), and Learning Value (six distinct RLVR mechanisms), with strong Feasibility once the engine
was de-risked.

## What it is

A single-file, zero-dependency lab. One real policy-gradient engine on the Countdown game, surfaced
through six modules: Zero Trainer (flagship live GRPO), Advantage Studio, Reward Hacking Arena, KL
Leash, Algorithm Arena, pass@k Sharpening.

## Engineering notes / lessons

- **De-risk the ML before the UI.** Prototyped the GRPO learner in Node *first*. Discovered that
  cross-instance *generalization* with a tiny MLP plateaus ~50%, but **single-instance GRPO solves
  19/20** problems crisply in ~1s. Pivoted the flagship to single-instance ("watch it solve THIS
  problem"), which is both more reliable and more pedagogically vivid. Lesson: pick the framing the
  math actually supports, don't fight the optimizer.
- **Reward hacking needs a reward that's actually hackable *and* achievable.** First attempt ("target
  appears as an intermediate") was too sparse to optimize — the gap came out *negative*. The **dense
  proximity reward** produces a clean, dramatic, honest ~45-point gap (reward 0.90 vs true solve
  0.45). Swapped it to be the module default.
- **Exact KL is cheap here.** Because the action set is tiny, KL(π‖ref) and its gradient are computed
  exactly over full distributions at each visited state (no k3 estimator needed). Reconstructed the
  reference logits from the same per-action feature vectors cached during the forward pass.
- **Removed dead code before shipping** (a placeholder KL branch in `trainStep` that would have thrown
  if ever reached) — per the house build-lesson about silent breakage.
- **Validated for real:** all 8 `<script>` blocks pass `new Function()` syntax checks; a Node harness
  re-ran the engine's four headline claims; and Playwright (pre-installed Chromium) drove all six
  modules with **zero console errors**, confirming live convergence, the hacking gap, the KL frontier,
  the algorithm race, and pass@k sharpening in a real browser.

## Verified results (offline)

- Single-instance GRPO greedy-solve: **19/20** random Countdown problems.
- pass@k monotonic, **8% → 79%** for the base policy; after GRPO, **pass@1 40%** approaches base
  **pass@16 57%** — textbook sharpening.
- Reward hacking gap: proximity **0.47**, verifier **0.00**.
- KL(π‖ref) rises as β falls (0.215 → 0.468 → 0.654 for β = 0.4 → 0.08 → 0).

## Stack

Vanilla HTML/CSS/JS, Canvas 2D, ~1,000 lines, one file. `vercel.json` = cleanUrls + security headers.
MIT.
