# RLVRLab — Reinforcement Learning with Verifiable Rewards & GRPO

**Train a real reasoning policy in your browser.** RLVRLab implements *Group Relative
Policy Optimization* (GRPO) from scratch in dependency-free vanilla JavaScript and trains
a live neural policy on a verifiable reasoning task — the same algorithm that turned base
LLMs into reasoning models in 2025–2026, shrunk to something you can watch learn in real time.

> The **algorithm is the real thing** — group-relative advantages, a k3 KL penalty to a
> frozen reference, and exact policy-gradient ascent. Only the policy (a 2-layer MLP) and
> the task (3-number Countdown) are toy-sized. Every curve is computed from actual
> on-device training, seeded for reproducibility. No servers, no dependencies, no telemetry.

## Why this, why now

RL-for-reasoning is the defining thread of the 2025–2026 AI wave: DeepSeek-R1 brought
**RLVR** (RL with Verifiable Rewards) to the mainstream, **GRPO** made critic-free training
cheap, and a wave of variants (Dr. GRPO, GSPO, RLOO) and findings (high-entropy "forking
tokens" carry the gradient) followed. RLVRLab is a hands-on lab for that whole landscape —
built for people who learn by turning the knobs.

## The task

**Countdown-mini.** Given three numbers and a target, the policy builds a left-to-right
arithmetic expression by choosing an operator + operand at each step. The reward is
**verifiable**: `value == target` — no learned reward model, just a checker. A tiny MLP
policy discovers arithmetic through trial, reward, and gradient.

## The six modules

1. **GRPO Trainer** — watch a policy climb from 0% to ~50% pass@1. Live reward/accuracy/entropy
   curves, sampled rollouts annotated with their group-relative advantage `A`. Tune group size
   `G`, learning rate, KL `β`, and toggle std-normalization (→ Dr. GRPO).
2. **Algorithm Arena** — race five advantage estimators on identical seeds and prompts:
   REINFORCE, RLOO, GRPO, Dr. GRPO, GSPO. Same network, same reward — only the baseline math
   differs, and the dynamics diverge.
3. **Reward Hacking** — swap the reward function and watch *measured reward* diverge from
   *true accuracy*. Format-only and shaped rewards saturate near 100% while the policy learns
   nothing — Goodhart's law, live. This is why "verifiable" matters.
4. **Forking Tokens** — reproduce the 2026 result that RL's gradient concentrates on a minority
   of high-entropy decision points. Give two learners the same token budget: one spends it on
   the highest-entropy tokens, the other on random ones. Entropy wins by ~2× at a 20% budget.
5. **KL & Reference** — the over-optimization frontier. Train against a *proxy* reward and sweep
   `β`: too little KL and the policy over-optimizes the proxy (true accuracy falls); too much and
   it never learns. The peak is the knee — the same alignment-tax curve that governs RLHF.
6. **DPO vs RLVR** — offline preferences vs online verifiable rewards. DPO learns from a fixed
   dataset of (chosen ≻ rejected) pairs with a closed-form loss; RLVR samples and verifies online.
   Same policy, same task — compare the trajectories and the trade-offs.

Plus a **Primer** tab decoding the acronym soup (RLVR, GRPO, Dr. GRPO, GSPO, RLOO, DPO, KL leash,
forking token, reward hacking) and stating exactly what's real here vs. in a frontier lab.

## What's under the hood

- **Policy** — 2-layer `tanh` MLP over 17 hand-crafted state features → masked softmax over a
  13-action space (choose first number, STOP, or a joint (operator, operand) combine move).
- **Gradients** — exact policy-gradient backprop, implemented by hand (no autograd). The k3 KL
  penalty gradient `β·(π_ref/π_θ − 1)` is applied per sampled token; an optional entropy bonus
  keeps exploration alive. Adam optimizer.
- **GRPO advantage** — for each prompt, sample `G` rollouts, `Aᵢ = (Rᵢ − mean)/std`. Toggle the
  std term for Dr. GRPO; RLOO uses a leave-one-out baseline; GSPO normalizes at sequence level.
- **Reproducible** — seeded mulberry32 RNG throughout, so every run is deterministic.

## Run it

It's a single static file. Open `index.html`, or serve the folder:

```bash
python3 -m http.server 8000   # then visit http://localhost:8000
```

**Keyboard:** `1`–`7` switch tabs · `Space` runs/pauses the active trainer.

## References

- Shao et al., *DeepSeekMath* (GRPO) — arXiv:2402.03300
- DeepSeek-AI, *DeepSeek-R1* — arXiv:2501.12948
- Liu et al., *Understanding R1-Zero-Like Training* (Dr. GRPO) — arXiv:2503.20783
- Zheng et al., *Group Sequence Policy Optimization* (GSPO) — arXiv:2507.18071
- Ahmadian et al., *Back to Basics: REINFORCE / RLOO for LLMs* — arXiv:2402.14740
- Wang et al., *Beyond the 80/20 Rule: High-Entropy Minority Tokens Drive RLVR* — arXiv:2506.01939
- Rafailov et al., *Direct Preference Optimization* — arXiv:2305.18290
- Gao et al., *Scaling Laws for Reward Model Over-optimization* — arXiv:2210.10760
- Skalse et al., *Defining and Characterizing Reward Hacking* — arXiv:2209.13085

*Educational reconstructions of the algorithms, not the original implementations.*

## License

MIT © [middesurya](https://github.com/middesurya)

---

Part of the [Daily Webapp](https://github.com/middesurya) series — one production-ready,
innovative build a day.
