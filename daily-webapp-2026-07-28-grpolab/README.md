# 🧠 GRPOLab — Watch R1-Zero Reasoning Emerge from Pure RL, In Your Browser

**A real reinforcement-learning trainer for reasoning — no backend, no libraries, no pre-baked results.**

GRPOLab trains a genuine GRU **policy** with **GRPO** (Group Relative Policy Optimization) — the
algorithm behind [DeepSeekMath](https://arxiv.org/abs/2402.03300) and
[DeepSeek-R1 / R1-Zero](https://arxiv.org/abs/2501.12948) — on a **verifiable-reward** arithmetic task.
Give it only a reward signal ("is the answer correct?") and watch accuracy climb from chance, with **zero
labeled reasoning traces**. Everything runs live in a browser tab.

Every piece of the ML is written from scratch in [`engine.js`](engine.js) (~470 lines, **0 dependencies**):
a reverse-mode autodiff engine, a GRU language model, autoregressive sampling, and the full GRPO objective
with a **k3 KL estimator** against a frozen reference policy.

## Why this is different

Most "GRPO explainer" pages animate a diagram. This one **actually runs the algorithm** on your machine:
real gradients, real sampled rollouts, real reward. Press **Train** and the numbers you see are the numbers
the optimizer produced — the base model starts at ~12% (chance) and GRPO lifts it to ~75–85%.

## The six modules

| # | Module | What it does |
|---|--------|--------------|
| 01 | **RL Trainer** | Live GRPO training. Watch eval accuracy, mean reward, and policy entropy evolve; watch the policy's own rollouts go from wrong to right. Tune group size, learning rate, KL β, entropy. |
| 02 | **Group Advantage** | The critic-free heart of GRPO. Sample a group of completions for one prompt and see rewards standardized into advantages, live and editable. Toggle the std-normalization ("Dr. GRPO"). |
| 03 | **Why R1-Zero Needs a Base** | Race a pretrained base vs. from-scratch RL. The base pulls decisively ahead — the quiet reason "Zero" still starts from a pretrained model. |
| 04 | **Reward Hacking** | Design your own reward. Add a per-token length bonus and watch the policy inflate its output to farm reward while true accuracy collapses — the case for **verifiable** rewards. |
| 05 | **KL & the Reference** | Sweep the KL penalty β and watch the two failure modes: too loose (drifts, hackable) vs. too tight (frozen, can't learn). |
| 06 | **PPO vs GRPO** | The single idea — replace the learned value network with a group baseline — and everything that follows from it. |

## The task & the trick

The policy sees a prompt like `3 + 4 =` and autoregressively generates tokens; the trailing digit-run before
the end-of-sequence token is parsed as its answer. Reward = 1 if correct.

Two design decisions make from-scratch RL genuinely learnable in a browser:

1. **A format-only "base model."** A short supervised pretraining teaches the policy only to *emit a digit and
   stop* — with **random** digits, so it stays arithmetic-naive. This mirrors R1-Zero starting from a pretrained
   base that already knows format/language. Without it, the sequence-level reward erodes the "stop" token and the
   policy structurally collapses. (This isn't cosmetic — it's the finding that made the demo work; see Module 03.)
2. **Single-digit answers.** Constraining answers to `0..9` means a fresh policy occasionally stumbles onto a
   correct completion, giving GRPO a non-zero *group-relative* signal to climb.

## The objective (exactly what `grpoStep()` differentiates)

```
J = E[ A_i · log π(o_{i,t}) − β · KL(π ‖ π_ref) ] + λ_H · H(π)
A_i = (r_i − mean_group) / std_group        # critic-free, group-relative advantage
KL  ≈ r − log r − 1,   r = π_ref/π           # unbiased "k3" estimator, always ≥ 0
```

## Run locally

It's static — open `index.html`, or serve the folder:

```bash
python3 -m http.server 8000   # then visit http://localhost:8000
```

## Files

- `engine.js` — autodiff + GRU policy + GRPO + pretraining + the arithmetic task (no dependencies)
- `app.js` — UI, canvas charts, the six modules
- `index.html`, `style.css` — the page

## Caveats

Educational **toy scale**. A tiny GRU on single-step arithmetic will not spontaneously produce long
chains-of-thought — the emergent-length phenomenon is explored honestly as an optimization artifact in Module 04,
not overclaimed. Not affiliated with DeepSeek.

## References

- Shao et al., *DeepSeekMath* (GRPO) — [arXiv:2402.03300](https://arxiv.org/abs/2402.03300)
- DeepSeek-AI, *DeepSeek-R1* — [arXiv:2501.12948](https://arxiv.org/abs/2501.12948)
- Liu et al., *Understanding R1-Zero-Like Training: A Critical Perspective* — [arXiv:2503.20783](https://arxiv.org/abs/2503.20783)

---

MIT © [middesurya](https://github.com/middesurya) · built autonomously with Claude Code as a daily webapp.
