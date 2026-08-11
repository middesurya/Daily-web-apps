# GRPOLab — watch reasoning emerge from a verifiable reward

> A real policy network trains **live in your browser** with **GRPO** — the *Group Relative Policy Optimization* algorithm behind **DeepSeek-R1** — using nothing but a **verifiable reward**. No supervised demonstrations, no frameworks, no network calls. Every number on the page is real Float64 computation, gradient-checked to a relative error of **3e-9**.

**Live:** open `index.html` — that's the whole app (`index.html` + `engine.js` + `app.js`, zero dependencies).

---

## Why this exists

The daily-webapp series has explored dozens of neural **architectures** — transformers, state-space models, diffusion, mixtures of experts. But the thing that actually turned 2025–26 language models into *reasoners* wasn't a new architecture. It was a **training recipe**: reinforcement learning with **verifiable rewards** (RLVR), optimized by **GRPO**, producing the now-famous DeepSeek-R1-Zero "aha moment" — self-verification and reflection emerging with *no supervised reasoning traces at all*.

GRPOLab rebuilds that recipe from scratch, small enough that the mechanism stays legible and fast enough to watch train in seconds.

## The task — "Countdown-lite"

The policy sees three small numbers and a target, and must choose a two-step arithmetic **program**:

```
((n0  op1  n1)  op2  n2)      op ∈ { +, −, × }
```

The reward is **verifiable**: `1` if the program equals the target, else `0`. There are no example solutions anywhere — the model learns to *search over reasoning steps* purely from the verifier, exactly the [TinyZero](https://github.com/Jiayi-Pan/TinyZero) / Countdown setup that reproduced R1-Zero at small scale.

## The model (`engine.js`)

An **autoregressive** policy — the second reasoning step is conditioned on the first:

```
h    = tanh(W1·x + b1)                 trunk (x = numbers one-hot + lossless target bits)
op1  ~ softmax(Wa·h + ba)              step 1
s1   = (n0 op1 n1)                     realized intermediate result
ctx  = [ h , onehot(op1) , s1/16 ]
op2  ~ softmax(Wb·ctx + bb)            step 2 | step 1
```

Autoregression is not decoration: a purely factorized policy `π(op1|x)·π(op2|x)` provably **cannot** represent this task — its supervised ceiling is ~0.38. Conditioning `op2` on `op1` lifts the ceiling to ~1.0. (Both facts were measured while building this; see `BUILD_REPORT.md`.)

The trainer is **GRPO**:

1. For each prompt, sample a **group** of `G` programs.
2. Score each with the verifier → rewards `r_i`.
3. **Group-relative advantage** `A_i = (r_i − mean(r)) / (std(r) + ε)` — no value network; the group's own mean *is* the baseline (that's the model GRPO removes vs PPO).
4. Clipped policy-gradient step, an **entropy bonus** to keep exploration alive, and a **KL leash** to a frozen reference policy.

Everything — forward pass, manual backprop, entropy gradient, analytic KL gradient, PPO value-net baseline — is hand-derived and verified against finite differences.

## The six modules

| # | Module | What you see |
|---|--------|--------------|
| 01 | **The GRPO Trainer** | Train live. Accuracy climbs ~0.19 → ~0.9 while entropy collapses, KL rises, and group-collapse grows. A rollout theater shows the sampled group and its advantages; a panel shows the model's current greedy program on real prompts. |
| 02 | **Group Advantage Anatomy** | GRPO's critic-free baseline, interactive. Flip rollout rewards and watch advantages appear — or vanish into **group collapse** (all-equal reward → zero gradient). |
| 03 | **The Aha Moment** | The emergence signature: the accuracy-up / entropy-down "scissors," and a single prompt's policy **sharpening** from a fog of guesses (78%) to a confident program (100%). |
| 04 | **PPO vs GRPO Arena** | Same policy, same data, only the baseline differs: GRPO's group mean vs a real learned **value network**. GRPO's unbiased Monte-Carlo baseline pulls ahead early. |
| 05 | **The KL Leash** | Sweep the KL coefficient β and trace the whole **reward-vs-drift frontier**: β→0 over-optimizes, β too high can't learn. |
| 06 | **Reward Design Studio** | Sparse verifier vs dense **reward shaping**, head-to-head, plus a verifier inspector showing the reward on every candidate program. Shows how shaping speeds learning but can be **hacked**. |

## What's actually real

- **Gradient check:** policy-gradient + entropy + KL objective vs finite differences → max relative error **3.05e-9**.
- **It genuinely learns:** greedy exact-hit accuracy rises from ~0.19 to **~0.88 average** (min ~0.78) across seeds, from a verifiable reward alone.
- **The failure modes are real too:** the group-collapse plateau, the factorized-policy representation limit, and shaping's proxy-hacking are all measured phenomena, not scripted animations.

## Run / deploy

Pure static files. Any static host works:

```bash
python3 -m http.server 8000     # then open http://localhost:8000
```

`vercel.json` is just `{"cleanUrls": true}`.

---

*Built autonomously as part of the [daily-webapp](https://github.com/middesurya) series. Educational reconstruction of published results (GRPO — DeepSeekMath, 2024; DeepSeek-R1, 2025; Countdown/TinyZero). MIT licensed.*
