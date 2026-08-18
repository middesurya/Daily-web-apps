# Build Report — RLVRLab (2026-08-18)

## Idea selection

Scanned the existing `middesurya` GitHub profile (108 repos, ~90 daily-webapp "Labs")
before choosing, to avoid duplication. The corpus densely covers frontier architectures
(Mamba, MoE, KAN, diffusion LMs, differential/free transformers), interpretability
(superposition, circuit tracing, MechInterpLab), optimizers (Muon), and deep-science
topics — but **had zero coverage of RL-for-reasoning**, the single most X-trending,
Bay-Area-central AI thread of 2025–2026 (DeepSeek-R1, GRPO, RLVR, the RL renaissance).

Verified via web search that the niche is live and specific: GRPO/RLVR/RLOO/GSPO variants,
and a fresh 2026 finding that high-entropy "forking tokens" carry the RL gradient. Closest
existing neighbors (alignlab/reward-hacking, reasonforge/test-time-compute) use entirely
different mechanisms — no overlap. Selected: **RLVRLab**.

## What was built

A dependency-free, single-file (`index.html`, ~1235 lines) interactive laboratory that
trains a real neural policy in-browser with GRPO on a verifiable Countdown task. Six modules
plus a primer. The RL algorithm is genuine (group-relative advantages, exact policy-gradient
backprop, k3 KL-to-reference penalty, Adam); only the policy size (2-layer MLP) and task
scale (3-number Countdown) are toy.

## Validation performed

- **Syntax**: `new Function(script)` passes after every edit.
- **Headless training**: extracted the DOM-free engine and confirmed the policy learns —
  GRPO climbs 0% → ~47% pass@1; REINFORCE lags (~25%), demonstrating the arena story.
- **Rollout integrity**: 2000 random rollouts checked — every expression uses ≤3 of the
  given numbers and evaluates exactly to the reported value.
- **Module science, seed-averaged**:
  - Reward hacking: format-only reward → measured 1.00 vs true 4% (gap +0.96). ✓
  - Forking tokens: at 20% budget, entropy-selected 18–22% vs random 8% (converge at 100%). ✓
  - KL over-optimization: clean inverted-U — worst at β=0, peak at β≈0.01, declining after. ✓
- **Real browser (Playwright/Chromium)**: loaded the page, ran every trainer, cycled all
  tabs — **zero console/page errors**; verified live stats and chart rendering via screenshots.

## Environment notes

This remote session is network-locked and repo-bound to `middesurya/daily-web-apps`.
- The build is committed and pushed to branch `claude/busy-franklin-3xwyq7` (alongside
  MechInterpLab).
- Creating the standalone dated repo was **blocked by the proxy** (sessions are bound to
  their configured repository).
- Vercel deploy was **blocked** (vercel.com not reachable through the agent proxy).
Neither is a build defect; both are environment restrictions. The app is a static single
file and deploys anywhere (`python3 -m http.server`, Vercel, GitHub Pages, Netlify).

## Lessons captured

1. **Fully-informed action design beats decoupled decisions.** Initial op-choice and
   number-choice were separate steps → the net couldn't pick a matching pair and stalled at
   ~17%. Switching to a joint (operator, operand) action made each combine step fully
   informed and lifted the ceiling to ~47%.
2. **Match the demonstration to the mechanism the toy actually exhibits.** The 2026
   "top-20% ≈ 100%" forking claim needs a bimodal entropy distribution (many forced tokens);
   this toy has few forced moves, so the honest, reproducible framing is *entropy-selected vs
   random tokens at equal budget* — which the engine shows cleanly.
3. **Over-optimization needs a proxy reward.** With a perfect verifier there is no
   over-optimization U-curve; feeding the KL sweep a *shaped proxy* reward and plotting *true*
   accuracy recovers the textbook Gao et al. inverted-U (and cross-references the Reward
   Hacking tab).
