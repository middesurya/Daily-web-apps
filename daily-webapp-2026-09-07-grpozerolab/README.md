# GRPO-Zero Lab

**Train a real reasoning model with the DeepSeek-R1 recipe — live in your browser.**

> No pretraining. No value network. No teacher gradients. Just a tiny transformer, a *verifiable reward*, and **Group Relative Policy Optimization** discovering how to solve the Countdown game from scratch.

![status](https://img.shields.io/badge/type-daily--webapp-35e0d0) ![ml](https://img.shields.io/badge/RL-GRPO%20%2F%20RLVR-f472b6) ![deps](https://img.shields.io/badge/dependencies-none-4ade80) ![license](https://img.shields.io/badge/license-MIT-blue)

---

## What this is

Since OpenAI's o1 and DeepSeek-R1, the frontier of post-training moved from imitation to **reinforcement learning with verifiable rewards (RLVR)** — and the workhorse algorithm is **GRPO**, the critic-free method introduced in DeepSeekMath. It is the single most-discussed idea in Bay-Area / ML-X circles right now.

GRPO-Zero Lab lets you *watch it happen*. Everything runs in one browser tab with **zero dependencies**:

- a from-scratch **reverse-mode autograd engine** (matrix `Tensor` with backward closures),
- a **2-layer causal transformer** policy (~40k parameters, single-head attention, GELU MLP, LayerNorm),
- a faithful **GRPO optimizer** — group-relative advantages, PPO-clip surrogate, KL-to-reference penalty, Adam,
- the **Countdown** task with a verifiable reward.

Press **Train** and a network sitting at 0% climbs to solving puzzles — and you can read the **group-relative advantage** assigned to every rollout, live.

## The task — Countdown, made verifiable

You are shown `K` numbers (1–9) and a target. The policy must autoregressively emit an arrangement — *which* number, then an operator (`+ − ×`), left-to-right — that evaluates to the target.

```
prompt:      N = [3, 7, 2]   target = 17
good rollout: S1 × S2 + S0   →   7 × 2 + 3 = 17   ✓   reward 1.0
```

The reward is **verifiable**: we simply evaluate the expression. Exact hit → `1.0`; otherwise a shaped partial reward for getting close. No human labels, no reward model — only a checker. That is RLVR in miniature.

## The algorithm — GRPO in one line

PPO needs a value network to estimate a baseline. GRPO's insight: for each prompt, sample a **group** of `G` answers and use their **mean reward as the baseline**. The advantage is a within-group z-score:

```
Aᵢ = ( rᵢ − mean(r₁…r_G) ) / std(r₁…r_G)
```

The training objective, exactly as implemented in `engine.js`:

```
maximize  E[ min( ρ·A , clip(ρ, 1±ε)·A ) ]  −  β · KL(π ‖ π_ref)
          ρ = π(a|s) / π_old(a|s)          (PPO importance ratio)
          KL via the k3 estimator          π_ref refreshed as a trust region
```

With `μ = 1` inner epoch the ratio is 1 and this reduces to REINFORCE with the group baseline — the simplest true GRPO. Raise `μ` to reuse each batch with real PPO clipping.

## What you can play with

| Control | Effect |
|---|---|
| **Difficulty** | 2 (easy) / 3 (standard) / 4 (hard) numbers to combine |
| **Learning rate**, **β (KL)**, **temperature**, **entropy bonus** | the RLVR knife-edge — watch collapse vs. under-commitment |
| **Group size G**, **batch**, **PPO epochs μ** | the sampling / update budget |
| **Constrained decoding** | mask logits to the valid grammar (on) vs. free-form tokens (off) |
| **Try the policy** | greedy-decode the *current* network on your own puzzle |

Live charts track **mean reward**, **exact-match rate**, **KL to reference**, and **policy entropy**. The rollout viewer shows a sampled group with each completion's value, reward, and **colored advantage** — the clearest possible picture of how GRPO builds its baseline without a critic.

## Run locally

It's static. Any file server works:

```bash
python3 -m http.server 8099   # then open http://localhost:8099
```

Files:

- `index.html` — UI, styling, science explainer
- `engine.js` — autograd, transformer, Countdown task, GRPO trainer (also runs under Node)
- `app.js` — training driver, charts, rollout viewer

The engine is Node-importable for headless experiments:

```js
const G = require('./engine.js');
G.setK(2);
const m = new G.Model({vocab:G.VOCAB.length, d:32, layers:2, maxlen:12});
// … see the repo's test harness pattern
```

## Honest scope

This is an **educational reconstruction**, not a production model. It's a ~40k-parameter toy on a bounded arithmetic task; on *easy* mode it reaches ~55–65% exact-match greedy accuracy in a couple of minutes on a laptop, and harder modes are genuinely hard for a network this size. The point is not the score — it's that a scalar, checkable reward is enough for reasoning behavior to *emerge*, and that you can see the GRPO mechanism operate token by token.

## References

- Shao et al., *DeepSeekMath* (GRPO) — arXiv:2402.03300
- DeepSeek-AI, *DeepSeek-R1* — arXiv:2501.12948
- Countdown / TinyZero-style RLVR setups

## License

MIT — see [LICENSE](LICENSE). Part of the [daily-webapp](https://github.com/middesurya) series.
