# BUILD REPORT — RLVRLab (2026-08-01)

## What shipped

A single-file, zero-dependency interactive laboratory that **actually trains** a neural policy with **GRPO**
(and PPO/RLOO/REINFORCE) on a verifiable reasoning task, in the browser, with exact analytic gradients.

Live: `index.html` · 6 modules · ~1 MB HTML.

## Verification (all passed)

| Check | Method | Result |
|---|---|---|
| JS syntax | `new Function(script)` | ✅ valid |
| Learns the task | Node headless, 400 steps | 15.4% → **100%** greedy acc by step 100 |
| Gradients correct | Analytic vs central finite-difference | max rel error **1.6e-7** across W1/W2/b1/b2 |
| All 4 estimators run | REINFORCE/mean/RLOO/GRPO, 300 steps each | ✅ all converge |
| Reward hacking demo | Train on "contains-5" proxy | true acc **8%**, "5"-rate **100%** ✅ divergence |
| Scaling (L=2/4/5) | Independent trains | 100% / 88% / 95% — difficulty gradient ✅ |
| Browser integration | Playwright (chromium) across tabs | **zero** JS errors; trainer, gradcheck, arena all work |

## Design decisions

- **Position-factorized policy** (not autoregressive): keeps the network a real trainable MLP with *exact*
  gradients and fast convergence, while preserving the full RLVR objective (group sampling, verifiable reward,
  group baseline, PPO ratio+clip, KL-to-ref, multi-epoch). Honest "faithful vs simplified" section in Module 06.
- **Analytic KL gradient** over the categorical (V small) instead of the sampled k3 estimator — deterministic and
  gradient-checkable.
- **Unified trainer**: setting epochs=1 and large ε reduces the clipped-PPO update to vanilla GRPO policy gradient,
  so one code path drives every module.
- **Seeded RNG (mulberry32)** for reproducibility.

## Lessons / pitfalls hit

1. **Advantage = 0 at convergence is correct, not a bug.** Once the policy is near-deterministic, all group
   completions share a reward → std 0 → GRPO z-score 0. Shown live in the rollout table; it *is* the "no signal
   left" phenomenon and worth surfacing rather than hiding.
2. **Easy tasks flatten the estimator arena.** On a task all four estimators can solve, final accuracy converges;
   the real, honest differentiator is **gradient variance** — so the arena leads with a variance meter, not just curves.
3. **Reward hacking needs a proxy that's *correlated but leaky*.** "Contains the max digit" is correlated with big
   targets yet trivially gameable — produces a crisp Goodhart gap.
4. Reused the house CSS system (dark scientific-lab theme, tabs, canvas charts) for corpus consistency; fresh
   teal/blue/amber accent palette to differentiate from prior labs.

## Ship

- Committed to working branch, published as `middesurya/daily-webapp-2026-08-01-rlvrlab` (public, MIT).
- Deployed to Vercel as static site (`{ cleanUrls: true }`).
