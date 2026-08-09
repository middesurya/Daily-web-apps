# SPEC — RLVRLab

## One-liner
An interactive, zero-dependency laboratory that trains a real policy with **GRPO / RLVR** live in the browser, reproducing the core results and failure modes of the 2025–26 reasoning-model wave.

## Why this idea (selection rationale)

Scored against the daily-webapp rubric — Novelty (3×), Feasibility (3×), Wow (2×), Learning (2×), Utility (1×):

- **Novelty (high).** The existing profile (github.com/middesurya) contains 40+ in-browser ML "labs" covering superposition, SAEs, circuit tracing, Mamba, flow matching, diffusion LMs, MoE, speculative decoding, muon, bitnet, energy-based/continuous-thought/differential/free transformers, and more — but **nothing on RL for reasoning**. GRPO/RLVR is the single biggest 2025–26 AI story (DeepSeek-R1, DAPO, the o-series) and the most-trending topic on AI-X, yet it was absent. This fills the conspicuous gap.
- **Feasibility (high).** RL-from-scratch is notoriously sample-hungry, so a random policy would never learn in-browser. Solved by mirroring the *real* pipeline: a brief supervised warm-start creates a capable base, then GRPO runs on top. Validated in Node before any UI work.
- **Wow (high).** You watch reward hacking happen — the model learns to answer `00` to game a lazy grader while true accuracy collapses. You watch entropy crater. These are visceral, not abstract.
- **Learning (high).** Engages the *live* research discourse (advantage collapse, clip-higher, the sharpening-vs-learning debate), not a stale textbook demo.
- **Utility (medium).** A genuine teaching tool for anyone trying to understand why RLVR works and where it breaks.

## Scope

Single `index.html`, vanilla JS, Canvas 2D, dark theme, zero dependencies. A companion `engine.js` is byte-identical to the inlined engine and is the target of Node tests.

### Environment
Verifiable arithmetic: prompts `a op b` for `a,b ∈ 0..9`, `op ∈ {+, ×}`. The answer is a two-token (tens, units) number. Reward is computed by a **verifier** — honest (both digits) or deliberately imperfect (units-only; round-number).

### Policy
Learned embeddings (operand a, operand b, answer position, previous digit) → sum → MLP(D=16 → H=64, tanh) → logits over 11 digit tokens. Autoregressive over the 2 answer positions. Intentionally tiny.

### Algorithm (the real thing, miniaturised)
1. **SFT warm-start** → base model.
2. Sample **G** completions per prompt (temperature).
3. **Verifiable reward** per completion.
4. **Group-relative advantage** = (r − group_mean) / (group_std + ε). (Dr.GRPO variant: drop the std scaling.)
5. **PPO ratio** vs the sampling policy with **asymmetric clipping** (clip_low, clip_high = DAPO clip-higher).
6. **KL leash** to a frozen reference (k3 estimator), coefficient β.
7. **Entropy bonus** to sustain exploration.
8. **Adam** update; K inner epochs per batch.

## Modules
0. The GRPO Update — advantage table, no training.
1. Train a Reasoner — flagship live GRPO run with full controls + rollout viewer.
2. Entropy & Advantage Collapse — vanilla vs clip-higher+entropy race; entropy, accuracy, and live-signal curves.
3. The KL Leash — β sweep, reward–divergence frontier scatter.
4. Reward Hacking — proxy reward vs true accuracy under lazy/sloppy/honest graders; live outputs.
5. Sharpening vs Learning — pass@1 vs pass@8, before/after bars.
6. How it works — colophon + references.

## Acceptance criteria (all validated in Node + a Playwright browser sweep)
- SFT reaches ~100% on addition.
- GRPO raises sampled reward on top of the base.
- Clip-higher+entropy sustains entropy and reaches ≥ vanilla accuracy from an identical weak base.
- Round-number grader: proxy reward ≫ true accuracy (reward hacking).
- pass@1 gains > pass@8 gains (sharpening).
- Zero console errors across all six modules.

## Non-goals
Real language modeling, tokenization, GPU/WebGL, or matching absolute frontier numbers. The point is the *dynamics*, exact and legible.
