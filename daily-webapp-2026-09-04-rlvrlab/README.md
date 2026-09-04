# RLVRLab — Reinforcement Learning with Verifiable Rewards & GRPO Laboratory

**Train a real policy from scratch, in your browser, with actual GRPO — and watch reasoning emerge.**

Live demo: _(Vercel URL added on deploy)_ · Part of the [daily-webapp](https://github.com/middesurya?tab=repositories&q=daily-webapp) series.

RLVRLab is an interactive laboratory for the single most-discussed idea in AI in 2025–2026:
**reinforcement learning for LLM reasoning** — OpenAI o1, DeepSeek-R1-Zero, and the rise of
**GRPO** (Group Relative Policy Optimization), **RLVR** (RL with Verifiable Rewards), and
**agentic, multi-turn RL** with per-turn credit assignment.

Every training curve you see is produced by a **genuine, from-scratch RL trainer running in
your browser** — a tiny MLP policy, real manual backprop, group sampling, group-relative
advantages, a KL leash to a frozen reference, entropy regularization, and PPO-style clipping.
No servers. No libraries. No network calls. Open the console and watch the math run.

## The task

A verifiable reasoning MDP. Each problem is a list of `k` digits; the policy must output their
sum mod 10. At every step it chooses to **THINK** (read the next input into an accumulator — a
real scratchpad computation carried across the trajectory) or **STOP** (commit the answer read
off the accumulator). The reward is **verifiable** (`+1` iff the committed digit is correct).
Because the accumulator only reaches the true sum after all inputs are read, RL must **discover
that thinking first is worth it** — the o1 / DeepSeek-R1 phenomenon in miniature.

## The six modules

1. **GRPO Trainer** — train a policy live; watch sampled accuracy climb ~10% → 100%, reasoning
   length grow, entropy collapse, and the KL leash hold. Break it: crank β, kill the entropy
   bonus, or make compute expensive.
2. **Advantage Explorer** — sample a group of rollouts and see rewards become advantages under
   REINFORCE, a mean baseline, GRPO's z-score, and RLOO's leave-one-out. See why critic-free works.
3. **Reward-Hacking Sandbox** — turn on a flawed reward (length bonus, format-only credit, a leaky
   verifier) and watch reward rise while true accuracy collapses. Goodhart's law, made numeric.
4. **Credit Assignment** — the 2026 agentic-RL frontier: distribute one final reward across a
   multi-turn tool-use trajectory (outcome-only vs discounted vs process rewards vs Flow-GRPO).
5. **KL & Entropy Dynamics** — sweep the KL coefficient β and see the exploration/collapse
   tradeoff: too tight a leash learns nothing, too loose collapses.
6. **Objective Zoo** — race REINFORCE, mean-baseline, GRPO and RLOO on the same task, plus a
   family tree of RL-for-reasoning objectives (PPO, DPO, RLOO, GRPO, REINFORCE++, DAPO, Flow-GRPO).

## Run locally

It's fully static. Any static file server works:

```bash
npx serve .        # or: python3 -m http.server
```

Then open `http://localhost:3000` (or the printed port).

## Tech

Vanilla JS + Canvas. Three files, zero dependencies:
- `js/core.js` — the RL engine (RNG, task/MDP, MLP policy + manual backprop, GRPO update, advantage estimators, eval).
- `js/charts.js` — a small theme-aware canvas line/bar charting helper.
- `js/ui.js` — the app shell and all six modules.

Everything is deterministic given a seed. Deployed as a static site on Vercel (`{"cleanUrls": true}`).

## References

- DeepSeek-R1: *Incentivizing reasoning in LLMs through reinforcement learning*, Nature (2025).
- GRPO: *DeepSeekMath* (2024).
- RLOO: *Back to Basics: Revisiting REINFORCE-style optimization for RLHF* (2024).
- Flow-GRPO / rStar2-Agent / agentic RL surveys (2026).

## License

MIT © [middesurya](https://github.com/middesurya). Built autonomously with Claude Code.
