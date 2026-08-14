# GRPOLab — watch reasoning emerge from pure RL

> A real transformer policy, trained **live in your browser** with **Reinforcement Learning from Verifiable Rewards (RLVR)** — the recipe behind DeepSeek‑R1. No labels, no imitation: only a `0/1` checker says "correct." From‑scratch **Float64 reverse‑mode autodiff**, gradient‑checked to `~2e‑9`. Zero dependencies.

**Daily‑webapp for 2026‑08‑14.** In January 2026 the field's center of gravity moved from *teaching* models to reason (supervised imitation of human solutions) to *incentivizing* reasoning — hand the model only a verifier and let RL discover the skill. GRPOLab lets you run that loop, for real, on a tiny model, and watch capability emerge from a scalar reward.

---

## Why this is different

Most "RL demos" animate a pre‑baked story. **GRPOLab actually trains.** Every curve you see is produced by:

autoregressive sampling → verifiable reward → **GRPO** group‑relative advantage → backprop through a hand‑written autodiff graph → Adam step.

Nothing is faked, memoized, or scripted. The autodiff engine (matmul, LayerNorm, causal attention, GELU, softmax, embedding scatter) is checked against finite differences to a max relative error of **2e‑9**, and the RL objective (policy gradient + KL) to **2e‑8** (`node test.js`).

## The six modules

| # | Module | What you do |
|---|--------|-------------|
| 0 | **The Idea** | The GRPO loop and why deleting PPO's critic mattered. |
| 1 | **Rollout Theater** | Freeze one GRPO step: a group of completions, their `0/1` rewards, and the group‑relative advantages `Aᵢ = (rᵢ − mean)/std` that steer the update. |
| 2 | **GRPO Trainer** | The hero loop. Press **Train** and watch pass@1 climb from the floor, live — driven only by a checker. |
| 3 | **Algorithm Arena** | GRPO vs REINFORCE vs a learned‑critic baseline, ranked by **advantage variance** and multi‑seed curve stability. |
| 4 | **KL & Reference** | The leash: sweep β and watch reward‑vs‑drift trade off; a **reward‑hacking** demo shows Goodhart's law when β→0. |
| 5 | **Emergence Frontier** | The whole difficulty ladder at once, plus the test‑time‑compute view (pass@k, temperature). |

## The task ladder (and its ceiling)

RLVR extracts capability the base model *latently* has — it can't conjure skills a ~4k‑parameter network structurally can't represent. That ceiling is a feature, not a bug: emergence **and** its limits in the same lab.

| Task | Prompt → answer | Skill | Tiny‑model outcome |
|------|-----------------|-------|--------------------|
| **Echo** | `7 : → 7` | copy a token | solves (~0.9) |
| **Select** | `3 7 1 # 2 : → 7` | attend to an index | partial |
| **Count** | `3 1 3 ? 3 : → 2` | count occurrences | partial (~0.5) |
| **Parity** | `4 3 1 : → 0` | XOR over the sequence | near chance |
| **Sort‑3** | `3 1 2 : → 1 2 3` | multi‑token ordering | frontier |

## Run it

It's a static site — no build step.

```bash
# any static server
npx serve .
# or just open index.html in a browser
```

Deploy: `vercel --prod` (config is `{"cleanUrls": true}`).

## Tests

```bash
node test.js
```

Runs (1) a finite‑difference gradient check of the whole transformer, (2) a gradient check of the RL objective with KL, (3) an end‑to‑end check that GRPO raises pass@1 on a verifiable task using **only** a `0/1` reward, and (4) that group advantages are zero‑mean.

## Files

- `engine.js` — autodiff, tiny GPT, Adam, sampler, tasks, GRPO/REINFORCE/PPO‑baseline. Runs in Node and the browser.
- `index.html` — app shell, styling, chart helper.
- `modules.js` — the six interactive modules.
- `test.js` — gradient checks + learning sanity.

## References

- Shao et al., *DeepSeekMath: Pushing the Limits of Mathematical Reasoning* — introduces **GRPO** (arXiv:2402.03300)
- DeepSeek‑AI, *DeepSeek‑R1: Incentivizing Reasoning Capability in LLMs via RL* (arXiv:2501.12948)
- Schulman et al., *Proximal Policy Optimization* (arXiv:1707.06347)

Educational tool. The "policy" is a few‑thousand‑parameter toy transformer, not a language model. MIT licensed · built autonomously with Claude Code.
