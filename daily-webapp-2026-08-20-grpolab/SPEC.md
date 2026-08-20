# GRPOLab — SPEC

## The niche
The single defining trend of Bay Area AI in 2025–26 is **reasoning models trained by RL from verifiable rewards (RLVR)** — DeepSeek‑R1, the OpenAI o‑series, Kimi k1.5, and every downstream "thinking" model. The algorithm at the core is **GRPO** (Group Relative Policy Optimization). Existing entries in the `daily-webapp` series cover *alignment / reward‑hacking* generically (AlignLab, 2026‑06‑06) and the *reasoning‑over‑CoT* space (LatentReasonLab, CTMLab, TinyRecurseLab) but **not the RL algorithm itself**. That is the gap this project fills.

## Novelty vs the existing portfolio
Checked the 108 repos under `middesurya`:
- **AlignLab** covers RLHF / Constitutional AI / debate — *human‑feedback* alignment, not RLVR / GRPO.
- **LatentReasonLab / CTMLab / TinyRecurseLab / EBTLab** cover reasoning *architectures*.
- **GrokLab / DiffAttnLab / FreeXformerLab / DeltaRuleLab** train from‑scratch models but with supervised objectives.
- Nothing implements a policy‑gradient RL loop, and nothing implements group‑relative advantage. Zero overlap.

## Deliverable
A single‑file, zero‑dependency in‑browser lab that:
1. Trains a real policy with real GRPO on a fully verifiable reasoning MDP.
2. Uses hand‑written reverse‑mode autodiff, gradient‑checked on load.
3. Ships 6 interactive modules covering the algorithm's full anatomy.

## Modules
1. **GRPO Trainer** — full loop, live rollouts, learning curves, gradient‑check badge.
2. **The Group Baseline** — variance comparison across 4 baselines on a real group.
3. **The KL Leash** — β sweep + the k1/k2/k3 estimators from Schulman's note.
4. **Reward Hacking** — proxy‑vs‑verifier: proxy climbs, true success stalls.
5. **Algorithm Arena** — REINFORCE / +baseline / GRPO race with stability metric.
6. **Emergence & Test‑Time Scaling** — length↔accuracy co‑evolution, pass@k curve.

## Scoring
- **Novelty (3×):** 9 — fills the missing algorithm at the center of the era.
- **Feasibility (3×):** 9 — small MDP + tiny MLP means real GRPO fits in a browser tab.
- **Wow (2×):** 8 — "the model reasons for real, in front of you, from a 48 KB file."
- **Learning value (2×):** 9 — 6 orthogonal aspects of RLVR/GRPO, each a real experiment.
- **Utility (1×):** 7 — reference implementation & teaching lab for anyone learning R1‑style training.
Weighted: (3·9)+(3·9)+(2·8)+(2·9)+(1·7) = **95 / 100**.

## Success criteria (all met)
- ✅ Gradient check < 1e‑4 max rel err (measured: 1.6e‑9).
- ✅ GRPO learns Path‑to‑Target from ~19% to ≥95% success in ≤ 250 steps.
- ✅ Reward‑hacking demo: proxy reward keeps climbing while true success stalls.
- ✅ Algorithm arena: GRPO's jitter ≤ REINFORCE's and REINFORCE+baseline's.
- ✅ Single file, zero deps, offline‑capable.
