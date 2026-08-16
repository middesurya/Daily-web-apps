# Build Report — GRPOLab (2026-08-16)

## Idea selection

**Discovery.** Audited the author's GitHub (108 repos, ~50 in the `daily-webapp-*Lab`
series). Coverage is dense across architectures (Mamba, KAN, DeltaNet, Differential/Free
Transformers, Diffusion LMs, JEPA world models, TTT), optimizers (Muon), quantization
(BitNet), interpretability (CircuitTrace, GrokLab), **inference‑time** reasoning
(ReasonForge: MCTS/Best‑of‑N/ToT), and **broad** alignment (AlignLab: RLHF/reward‑hacking).

**Gap found.** No lab covers the *training‑time* RL algorithm that actually creates
reasoning models — **GRPO** under the **RLVR** paradigm (DeepSeek‑R1, o1). This is the
single biggest Bay Area / X AI story of 2025–2026 and the obvious missing counterpart to
ReasonForge (inference) and AlignLab (preference RL). High novelty, high trend‑relevance,
narrow niche, buildable as "real training in the browser."

**Score (Novelty×3, Feasibility×3, Wow×2, Learning×2, Utility×1):** top pick — fills the
one glaring gap with a faithful, verifiable implementation.

## What was built

A single‑file, zero‑dependency lab that trains a real policy with GRPO on a verifiable
MDP (Countdown‑mini). Seven modules; genuine analytic gradients; live finite‑difference
gradient check.

### Engineering highlights
- Hand‑derived backprop through the **clipped GRPO surrogate**, the **k3 KL estimator**,
  log‑softmax, and a 2‑layer MLP. Verified against finite differences: **max rel. error
  ≈ 9e‑8** (Node) / ~6e‑7 (browser, random seeds).
- Faithful GRPO: group‑relative standardized advantage, PPO clip, KL‑to‑reference, Adam,
  multiple inner epochs on `π_old` snapshots.
- Three estimators share one code path (REINFORCE / PPO‑critic / GRPO) for an honest arena.
- Reward hacking is *emergent*, not scripted: a fat format bonus + no KL leash makes the
  policy grab the cheap reward and drop true accuracy — measured live, with an
  auto‑generated verdict.

### Verification
- `node src/engine.js` gradient check passes (~1e‑7).
- GRPO learns Countdown‑mini: greedy accuracy 0.20 → 1.00, reward 0.05 → 1.00 in ~300 steps.
- Playwright headless run: **zero console errors**; all seven tabs functional; trainer
  reaches 100% greedy accuracy; arena races three estimators; KL verdict fires.
- `new Function()` syntax check on all inline scripts passes.

## Pitfalls avoided (per CLAUDE.md lessons)
- No `fetch()` — all logic embedded inline.
- `vercel.json` is just `{"cleanUrls": true}` (no catch‑all rewrites).
- JS syntax validated before commit.
- No dead code with hidden syntax errors.

## Lessons learned
1. **A toy MDP is the right scale for teaching an RL algorithm.** Single‑ or few‑step
   verifiable tasks let real GRPO converge in seconds while keeping the emergent policy
   human‑readable — far more convincing than a mocked animation.
2. **Sparse verifiable reward makes the "group must contain a success" intuition visceral.**
   All‑zero groups contribute zero gradient; learning is driven entirely by lucky
   successes — which is *exactly* why group size and exploration temperature matter in
   real RLVR. Surfacing this in the UI (Advantage Anatomy) is high‑value.
3. **Gradient‑checking a clipped, KL‑regularized objective is subtle** — the PPO clip
   subgradient must zero out in the correct (A‑sign × ratio‑bound) quadrants, and the k3
   KL derivative is `1 − exp(Δ)`. Getting the finite‑difference check to ~1e‑7 is the proof
   the branchy gradient is right.
4. **Reward hacking demos need a shaped proxy that *can* beat the true objective** — set
   correctness bonus low and a format bonus high so stopping early literally pays more.
