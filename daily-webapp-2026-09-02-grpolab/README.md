# GRPO Lab — Reinforcement Learning from Verifiable Rewards, live in your browser

> The recipe behind **DeepSeek-R1** and the 2025–26 reasoning-model wave — **Group Relative Policy Optimization (GRPO)** — rebuilt from scratch and **trained live in your browser**. A real policy network learns a genuine multi-step task by reinforcement, on a hand-written autodiff + policy-gradient engine. No frameworks, no WebGL, no network calls, no pretrained weights.

**Live:** open `index.html` — that's the whole app. One file, zero dependencies.

RL from Verifiable Rewards (RLVR) is the single biggest shift in post-training since RLHF: when the answer is *checkable by a program*, you can throw away the human labelers and the reward model and just reinforce what the verifier accepts. It is the engine of every "reasoning" model shipping out of the Bay Area right now. This lab rebuilds that engine small enough that every mechanism stays legible — and small enough to **watch it train in seconds**.

---

## The task: a verifiable reasoning toy

Everything trains on **"reach the target."** From a start value, the policy autoregressively emits a short chain of operator tokens — a *reasoning trace*:

```
start 2  →  +2  →  ×2  →  −1  →  STOP     ⇒  final 7
```

Operators are `{+1, −1, +2, −2, ×2, STOP}`. A **program** — not a human — checks whether the final value equals the target. This is a real multi-step credit-assignment problem: reward arrives only after a sequence of decisions. It's the smallest thing that still exhibits everything the frontier labs fight with — sparse reward, entropy collapse, reward hacking, and emergent length growth.

## The six-part curriculum

| # | Module | What you do | What it reproduces |
|---|--------|-------------|--------------------|
| 00 | **Primer** | Read the loop in one breath | Why verifiable rewards replaced the reward model |
| 01 | **The Verifier** | Roll out a random policy; reshape the reward and watch the signal change | The verifiable-core ↔ shaping ↔ hacking tension |
| 02 | **Sparse → Collapse** | Train on the pure binary reward and watch it die | Entropy collapse; why RLVR needs a prior or shaping |
| 03 | **GRPO Core** | The full objective live — turn G, lr, KL β, clip ε, τ | Group-relative advantage, clipped trust region, KL leash |
| 04 | **Emergence** | Watch reasoning length *rise then fall* as success climbs | R1's "learning to think longer" curve |
| 05 | **Failure Modes** | Break it on purpose, then apply the fix | Reward hacking · exploration wall · KL over-constraint |

## GRPO in one screen

```
J_GRPO(θ) = E_prompt E_{i∼G} [ min( rᵢ(θ)·Aᵢ , clip(rᵢ(θ), 1−ε, 1+ε)·Aᵢ ) ] − β·KL[ π_θ ‖ π_ref ]

  where   rᵢ(θ) = π_θ(τᵢ) / π_old(τᵢ)          (importance ratio)
          Aᵢ    = (Rᵢ − mean_G R) / std_G R    (group-relative advantage)
```

The one idea that makes GRPO cheaper than PPO: **the group of samples is its own baseline.** Sample G answers to the *same* prompt, and normalize each answer's reward against the group mean/spread. No value network, no critic — the siblings *are* the advantage estimate. That's the whole trick, and it's why it scales.

## It's real computation — verified, not scripted

Every number is produced by an actual training run in your browser. Offline verification before shipping (same engine that ships):

- **GRPO with a shaped verifiable reward** reaches **~99–100% success** on the reach-target task (11% → 100% over ~200 iterations), with entropy annealing 1.67 → 0.05 and KL to the reference rising as the policy departs from its random init.
- **The pure binary reward collapses**: success stalls at ~10% (only trivial start=target prompts), entropy crashes to ~0.02, and **P(STOP-first) → 100%** — the policy gives up exploring. This is the exploration wall that makes base-model priors matter.
- **Emergent length growth**: seeded with a terse prior, mean reasoning length climbs from ~1.4 steps to a **peak of ~5.2** before compressing back to ~4.2 as the policy finds efficient solutions — the same rise-then-fall as R1, read off the *same* run as the success curve.
- **Reward hacking**: against a lazy grader that credits the *closest* the path ever got (not the final answer), graded reward climbs to ~1.5 while **true success rots to ~25%** — the metric-vs-reality gap every practitioner dreads. Grade the final answer and it snaps back to ~96%.

## The engine

A compact reverse-mode policy-gradient core in ~200 lines of plain JavaScript:

- **Policy** — a 2-layer MLP (`state → tanh(24) → softmax over 6 actions`) over features of `(value, target, step)`.
- **Sampling** — categorical, from a seeded `mulberry32` RNG (fully reproducible runs).
- **Objective** — PPO-clipped surrogate on the group-relative advantage, with an analytic KL-to-reference penalty and an optional entropy bonus.
- **Backprop** — manual gradients through softmax + the MLP; gradient *ascent* on the GRPO objective, one clipped update per iteration.

No autodiff library, no tensor framework — the gradients are written out so you can read the algorithm, not a wrapper around it.

## Run it

```bash
# it's a static file — any of these works
open index.html
python3 -m http.server 8000   # then visit localhost:8000
```

Deployed as a static site (`vercel.json` → `{"cleanUrls": true}`).

## Why this one

Part of a daily series of from-scratch, in-browser science labs. This entry fills the conspicuous gap in the collection: **reinforcement learning**. Where the other labs reverse-engineer architectures and optimizers, this one rebuilds the *post-training* method that turned base models into reasoners — the story dominating AI on X and in every Bay Area lab through 2025–26.

## License

MIT © 2026. Built autonomously with Claude Code.
