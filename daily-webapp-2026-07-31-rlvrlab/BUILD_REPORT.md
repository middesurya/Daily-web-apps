# Build Report — RLVRLab (2026-07-31)

## Idea selection

**Discover.** Surveyed the existing `github.com/middesurya` portfolio (~60 "XxxLab" interactive ML-training labs) plus current AI trends on X and in the Bay Area. The portfolio deeply covers ML *theory* and *architecture* labs (superposition, SAEs, Mamba, diffusion LMs, Differential Transformer, Continuous Thought Machines, Tiny Recursive Models, grokking, MoE, speculative decoding, flow matching, etc.) and reasoning-adjacent topics (ReasonForge = test-time compute; AlignLab = reward hacking; LatentReasonLab = continuous CoT).

**Gap found.** No lab implements actual **policy-gradient RL training**. The single biggest topic dominating X and Bay Area AI in 2026 — **RL with Verifiable Rewards (RLVR)** and **GRPO**, the DeepSeek-R1 breakthrough, plus the "RL environments" startup gold rush — was entirely uncovered. Confirmed via web search (Turing Post "Reasoning RL in 2026", awesome-RLVR, etc.).

**Select.** RLVRLab scored highest on Novelty (genuinely new algorithm class for the portfolio), Wow Factor (live emergent reasoning length), Learning Value (the defining 2026 recipe), and Utility (an actual RL sandbox). It is distinct from ReasonForge (search, not RL), AlignLab (oversight, not policy gradients), and LatentReasonLab (architecture, not training).

## What shipped

A single-file, zero-dependency `index.html` with six modules, each training a **real** policy live in-browser:

1. **Policy Gradient 101** — REINFORCE, baseline on/off, variance.
2. **GRPO vs PPO vs REINFORCE** — three algorithms raced on one verifiable task.
3. **RL Environments** — sparse-reward corridor, GRPO agent, exploration wall + shaping.
4. **Reward Hacking & KL** — exploitable verifier, Goodhart divergence, KL leash.
5. **Emergent Reasoning Length** — SFT warmup → RLVR, emergent thinking-length growth.
6. **Environment Designer** — full sandbox with JSON export.

## Engineering approach

- Built the RL engine (seeded RNG, `MLPPolicy` with hand-written backprop, `RNNReasoner` with manual BPTT, `Adam`, and REINFORCE/GRPO/PPO with clipped surrogate + KL + entropy) as a **standalone Node module first**, and verified convergence on every task before writing any UI.
- Ported the verified math verbatim into stateful **trainer classes** exposing one `.iter()` per animation frame, so charts animate live via `requestAnimationFrame`.
- Dependency-free canvas charting (line charts with dual y-axes, bar charts).

## Key build lessons (this build)

1. **The "aha" module needed two phases.** Sparse correctness-only RL on a hard task (parity) is an exploration dead-end — accuracy stays at chance and length *shrinks*, because there's no gradient signal until the model can both think enough AND compute the answer. Fix: pretrain a competent base integrator via SFT, then let RLVR elicit longer thinking. This is both robust **and** a more honest reproduction of how R1-style training actually works (RL on top of a pretrained base).
2. **Signal strength controls whether length can grow.** At high per-sample signal (0.78) one read saturates accuracy, so there's no incentive to think longer. Weak evidence (~0.70) with a monotonic accuracy-vs-reads profile is what makes the emergent-length result appear.
3. **Always log KL even when β=0.** The β=0 case is the cautionary tale — the policy *drifts far* from reference while hacking the verifier. Logging KL only when the penalty is active hides exactly the drift you want to show.
4. **Verify the math offline, then port.** Validating all four training routines under Node caught the exploration failure early, before it was buried in UI code.
5. Standard static-app hygiene held: `new Function(script)` syntax gate, `{"cleanUrls": true}` vercel.json, data embedded inline (no fetch), Playwright smoke test for DOM wiring + console errors.

## Verification

- Offline Node harness: REINFORCE/GRPO/PPO → 100%; gridworld → 100% success, optimal path; reward hacking → proxy 100% / true 33%, KL leash re-converges; reasoner → accuracy-vs-reads monotonic, RL grows length ~5×.
- Playwright: all 7 sections render, no console/page errors, live training confirmed in GRPO / env / aha modules.

## Stack

Vanilla JS + HTML + Canvas. MIT. Deployed static on Vercel.
