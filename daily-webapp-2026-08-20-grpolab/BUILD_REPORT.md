# GRPOLab — Build Report (2026‑08‑20)

## Idea → selection
Scanned the existing 108 repos under `middesurya` before writing a line of code. The `daily-webapp-*` series has ~90 in‑browser "Labs" — most of 2026 has been from‑scratch **interpretability + architecture** labs (mech interp, differential attention, latent reasoning, CTM/TRM, free transformer, etc.), plus an alignment lab covering RLHF/reward‑hacking generically. There is **no lab implementing the RL algorithm at the center of the current reasoning era**: GRPO. That was the pick — narrow, breakthrough‑relevant, and mechanically implementable end‑to‑end in a browser tab.

## Trend signals it targets
- **DeepSeek‑R1** (arXiv:2501.12948) and follow‑ups made GRPO the de facto reasoning‑RL algorithm.
- Bay Area labs (Anthropic, OpenAI, Google, Meta) have publicly shifted training compute toward RLVR post‑training in 2025–26.
- The X/HN AI discourse of the last quarter is dominated by: reasoning traces getting longer, RLVR generalization, and "GRPO vs PPO vs REINFORCE" throughput debates.

## What ships
- **`index.html`** — one file, ~55 KB total, embeds all CSS and JS. No external fetches, no fonts loaded from the network.
- **`vercel.json`** — `{"cleanUrls": true}`.
- **`README.md`** — audience‑facing overview and citations.
- **`SPEC.md`** — spec / scoring / uniqueness check.
- **`BUILD_REPORT.md`** — this file.

## Engineering highlights
- **From‑scratch reverse‑mode autodiff** for the policy network (2‑layer MLP, Float64 arrays, hand‑coded forward + backward).
- **Gradient check on load**: the analytic backward is verified against finite differences on the *full loss* (policy‑gradient + exact KL to a reference). Max relative error printed in the UI; measured **1.6 × 10⁻⁹**.
- **Real GRPO update**: group rollouts, group‑relative advantages, per‑token gradient normalization, Adam.
- **Three algorithms in one arena**: REINFORCE, REINFORCE + running baseline, GRPO — same seed, same budget, same env; jitter (avg |Δsuccess|) is the honest comparison metric.
- **Exact KL** to the reference (small vocabulary makes it cheap); Module 03 also shows the three sampled estimators from Schulman's note including **k3** (unbiased, non‑negative — what R1 uses).
- **Reward‑hacking arena** with a purposely hackable proxy that over‑rewards length; the policy learns to pad traces while true success stalls — a working miniature of a real failure mode.

## Verification (run before ship)
| Check | Expected | Measured |
|---|---|---|
| Gradient check (analytic vs FD) | ≤ 1e‑4 max rel err | **1.6 × 10⁻⁹** ✓ |
| GRPO learns Path‑to‑Target (N=12, 250 steps) | success ≥ 95% | 98% ✓ |
| Reward hacking on proxy | proxy↑, true‑success flat/low | proxy 0.63→1.62 while true success stuck near 50% ✓ |
| Arena stability | GRPO jitter minimum in ≥ 2 configs | GRPO minimum jitter in both sparse & shaped configs ✓ |
| JS syntax | valid | `new Function(script)` OK ✓ |

## Lessons captured (added to CLAUDE.md)
- When comparing RL algorithms on a small env, **all three can hit 100% eventually** — the honest story is stability/jitter, not final accuracy. Report that instead of overclaiming.
- Reward‑hacking demos need a proxy that actually *rewards* the hack (here: length bonus + "near enough"), not just a mildly worse reward. Otherwise the graph looks the same as the good reward.
- For gradient‑checked labs, put the max relative error **on screen** as a live badge — it turns "trust me" into "I can see it works."
