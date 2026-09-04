# Build Report — RLVRLab (2026-09-04)

## Idea selection

Surveyed the existing `github.com/middesurya` profile first (~80 repos). The house style is a
long series of interactive in-browser science "Labs" (attention variants, Mamba/SSM, KAN, flow
matching, world models, interpretability, protein LMs, causal inference, QEC, …). Deliberately
avoided duplicating any of them.

Grounded the pick in current (Sep 2026) trends on X / the Bay Area AI scene via web search: the
dominant conversation is **RL for LLM reasoning** — GRPO, RLVR, and the 2026 shift to **agentic,
multi-turn RL with credit assignment** (Flow-GRPO, rStar2-Agent, DAPO). Critically, **no existing
repo covers RL at all** — a genuine, on-trend gap. Chose to build a deep, real-training lab rather
than an animation.

## What makes it solid (not a toy)

- A **real from-scratch RL trainer** runs in the browser: seeded RNG, a verifiable reasoning MDP,
  a tiny MLP policy with **manual forward + backprop**, group sampling, group-relative advantages,
  a KL-to-reference leash (exact per-state KL gradient), an entropy bonus (exact entropy gradient),
  and an Adam optimizer. Validated in Node that it learns 10% → 100% across many seeds.
- Six genuinely distinct modules, each teaching a real concept with live computation.

## Engineering log — the hard part was the RL, not the UI

The task/reward had to be **reliably learnable in seconds** yet still tell the emergent-reasoning
story. Several designs were tested and measured in Node before committing:

1. **11-action "compute the digit" task** — richest, but vanilla policy gradient couldn't reliably
   crack the exploration conjunction (learn *when* to stop AND *which* digit) from scratch without
   an SFT warmstart. Collapsed on many seeds. Rejected as a flaky flagship.
2. **Over-thinking drift** (reading past inputs corrupts the accumulator) made a narrow "correct
   ridge" between two failure basins; a hyperparameter sweep found *nothing* beat random. Kept it
   as an **opt-in toggle for the reward-hacking sandbox** (where a length bonus reliably drives
   accuracy to 0), not the default.
3. **Final design:** 2-action THINK/STOP with a deterministic accumulator readout + small compute
   cost. Reliably learns to 100% across every seed tested. The *learned* quantity is **how long to
   think** — exactly the o1/R1 "RL teaches models to think longer" narrative.

Other measured fixes:
- **Entropy bonus** implemented with the exact `dH/dz = -p(log p + H)` gradient to fight premature
  collapse under sparse reward (a real, load-bearing RL trick — and its own module).
- **Advantage Explorer** needed *reward variance* to be instructive; a fully-trained policy gives
  identical rewards (the "all-correct → no gradient" wall). Tuned to a very lightly-trained policy
  (~2 GRPO steps) at high sampling temperature so the group shows a genuine mix.
- **Headline metric** switched from greedy accuracy to a smoothed **sampled** accuracy: a zero-init
  argmax trivially "always thinks," so greedy read 100% before any training. Sampled accuracy
  honestly starts ~12% and climbs.
- **Objective Zoo race** converges in one greedy step on this easy task, so it plots smoothed
  sampled reward instead, with an honest caption that the methods differ mainly at the margins.

## Validation

- `node -e "new Function(...)"` syntax-checks all three JS files.
- Node harness confirms learning dynamics, reward-hacking divergence, KL/entropy tradeoffs, and
  advantage-mode behavior.
- Playwright (pre-installed Chromium) drove all six modules: **zero console/page errors**;
  screenshots verified desktop, mobile (390px), and light theme.

## Pitfalls captured for next time

- Static multi-file apps: classic `<script src>` tags (not ES modules) avoid `fetch`/CORS on
  static hosting. All logic client-side, no `fetch`.
- Canvas dual-axis charts: always scan data for the *max* even when the *min* is pinned, or the
  axis labels render `NaN`.
- Signed bar charts need a zero baseline (positive up / negative down), else negative bars grow
  upward and read backwards.

## Ship

- Repo: `middesurya/daily-webapp-2026-09-04-rlvrlab` (public, MIT).
- Deployed static on Vercel with `{"cleanUrls": true}`.
