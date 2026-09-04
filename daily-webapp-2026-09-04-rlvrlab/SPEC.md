# RLVRLab — Interactive Reinforcement Learning with Verifiable Rewards & GRPO Laboratory

**Build date:** 2026-09-04
**One-liner:** Train a real policy in your browser with GRPO on a verifiable reasoning task, and watch reward, KL, entropy, length, credit assignment and reward-hacking dynamics unfold — the 2026 RL-for-reasoning frontier, from scratch, zero dependencies.

## Why this idea

The single most-discussed area in AI on X and across the Bay Area in 2025–2026 is
**reinforcement learning for LLM reasoning**: OpenAI o1, DeepSeek-R1-Zero showing pure
RL elicits reasoning, and the rise of **GRPO** (Group Relative Policy Optimization),
**RLVR** (RL with Verifiable Rewards), and the 2026 shift to **agentic, multi-turn RL**
with per-turn credit assignment (Flow-GRPO, rStar2-Agent, RLOO, REINFORCE++, DAPO).

The builder's GitHub already hosts ~80 interactive science "Labs" — but **none cover RL
at all**. This fills a genuine gap with a narrow, deep, on-trend niche. It is not a
hand-wavy animation: it runs a real, from-scratch REINFORCE/GRPO training loop with real
gradients on a real verifiable task, in the browser, in seconds.

## Scoring
- Novelty (3x): 5 — no RL lab exists; agentic credit assignment is 2026 frontier.
- Feasibility (3x): 4 — real tiny-policy GRPO is tractable dependency-free in JS.
- Wow (2x): 5 — live emergent reasoning + reward-hacking you can trigger yourself.
- Learning value (2x): 5 — teaches GRPO/RLVR/credit-assignment concretely.
- Utility (1x): 4 — genuine educational tool for the hottest ML topic.

## The task (verifiable, tractable, real)

**"Countdown-lite" reasoning:** the policy must emit a short sequence of tokens forming a
chain-of-thought that resolves a tiny arithmetic/logic problem, ending in an answer token.
Reward is **verifiable**: +1 iff the emitted answer is correct (rule-based checker), with
optional format/length shaping to demonstrate reward hacking. The policy is a small
parameterised softmax controller (embedding + linear logits over a compact vocab, real
gradients via manual backprop). Group sampling → group-relative advantages → policy
gradient with a KL leash to a frozen reference. This is the actual GRPO recipe, shrunk.

## Modules (6)

1. **GRPO Trainer** — real from-scratch GRPO on the verifiable task. Live curves: mean
   reward, pass@1, KL-to-ref, policy entropy, mean response length. Controls: group size G,
   KL β, learning rate, temperature, clip ε. Watch reasoning emerge / entropy collapse.
2. **Advantage Explorer** — sample G rollouts on one prompt; visualise rewards →
   group-normalised advantages (r−μ)/σ. Compare critic-free GRPO vs REINFORCE (no baseline)
   vs PPO-style value baseline vs RLOO leave-one-out. Variance vs G.
3. **Reward-Hacking Sandbox** — RLVR with a *gameable* verifier. Toggle exploitable reward
   terms (length bonus, format-only credit, spurious keyword). Watch the policy find the
   loophole — "the reward is not the objective". Goodhart, live.
4. **Credit Assignment (Agentic)** — 2026 frontier: a multi-turn tool-use trajectory.
   Outcome-only reward vs process/per-turn reward vs Flow-GRPO-style group-normalised
   per-turn advantage with discounting γ. Interactive reward back-propagation over turns.
5. **KL & Entropy Dynamics** — the exploration/collapse tradeoff. Sweep KL β and
   temperature; see entropy-collapse vs drift, the KL leash, clip ratio, and the
   pass@k-vs-pass@1 diversity effect.
6. **Objective Zoo** — the 2026 landscape: REINFORCE, PPO, GRPO, RLOO, REINFORCE++, DAPO,
   DPO, RLVR. Real formulas, one-line intuition, tradeoffs, and a side-by-side learning-curve
   race on the same task.

## Tech
Single-page, dependency-free HTML + vanilla JS + Canvas/SVG. No build step. No network
fetches (all logic client-side). Deterministic seeded RNG for reproducibility. Deployed as
static site on Vercel (`{"cleanUrls": true}`).

## Design
Dark "lab instrument" aesthetic, monospace accents, theme-aware, responsive. Every module
self-contained; a left rail switches modules; a persistent glossary/footer with paper refs.
