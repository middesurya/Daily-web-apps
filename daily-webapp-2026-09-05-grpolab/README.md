# GRPO-Lab — train a reasoning policy with verifiable rewards, live in your browser

**Group Relative Policy Optimization (GRPO)** is the reinforcement-learning algorithm behind the
2025–26 wave of reasoning models — DeepSeek-R1 / V3.2 and the RLVR recipe now standard across Qwen,
Kimi and others. Most explainers hand you a finished loss curve. **GRPO-Lab lets you run the RL
yourself**, on a real (tiny) transformer, and break it in the instructive ways.

Everything trains from a **~600-line, dependency-free deep-learning stack** — a hand-written autodiff
tape, a tiny GPT, Adam, and the GRPO update — running in a Web Worker. No PyTorch, no TensorFlow, no
WebGPU, no CDN, no server.

![GRPO-Lab dashboard](preview.png)

## What it actually does

For every prompt the lab:

1. **Samples a group** of `G` completions from the policy `π_θ` (a from-scratch decoder-only transformer),
   recording each token's log-prob under the sampling policy `π_old`.
2. **Scores each completion with a verifier** — a *program*, not a learned reward model. For Arithmetic it
   parses the answer; for Countdown it parses and evaluates the expression and checks the numbers used.
   This is the essence of **RLVR** (RL from Verifiable Rewards).
3. **Forms the group-relative advantage** — the whole trick of GRPO, which *deletes the value network*
   that PPO needs:

   ```
   Aᵢ = ( rᵢ − mean(r₁…r_G) ) / ( std(r₁…r_G) + ε )
   ```

4. **Optimizes the clipped objective**, backpropagated through the transformer by the autodiff engine:

   ```
   J = 𝔼[ min( ρ·A , clip(ρ, 1−ε, 1+ε)·A ) ] − β·KL(π_θ ‖ π_ref) + c·H(π_θ)
       ρ = π_θ(a) / π_old(a)          KL via the low-variance k3 estimator  exp(Δ) − Δ − 1
   ```

Then it streams reward, accuracy, entropy, KL, completion length, reward decomposition, a **rollout
inspector** (every sampled completion coloured by reward, with its advantage), and a greedy evaluation
back to the page — all updating every step.

## Things to try

| Experiment | Slider | What you'll see |
|---|---|---|
| **Entropy collapse** | entropy bonus → 0 | policy commits early, exploration dies, reward plateaus |
| **Reward hacking** | correctness weight → 0 | 100 % format, ~0 % accuracy — Goodhart's law, live |
| **The KL leash** | KL β → 0 | policy drifts off `π_ref`, KL climbs unbounded, can collapse |
| **Length collapse** | switch to Countdown | policy shrinks its expression to a single lucky number |
| **RL needs a base** | turn off cold-start (SFT) | from random init GRPO never hits reward — nothing to reinforce |
| **PPO clipping** | inner epochs > 1 | the importance ratio leaves 1 and the clip actually engages |

The default first run tells the GRPO story in order: **format reward saturates first, then accuracy
climbs, while entropy bleeds down and KL creeps up.**

## The two environments

- **Arithmetic** — add two integers; dense partial-credit reward. Learns reliably; the hero demo.
- **Countdown** — reach a target from single-digit numbers with `+ − ×` (each used once); the trending
  RLVR task. Hard for a tiny from-scratch model, so it's where the failure modes (length/mode collapse,
  reward hacking) are easiest to provoke — honestly labelled as *hard mode*.

## Files

| File | What |
|---|---|
| `engine.js` | the whole ML stack: `Tensor` autodiff tape, `GPT`, `Adam`, environments, sampler, `grpoStep`, `sftStep`, `evaluate` |
| `worker.js` | runs the training loop off the UI thread, streams metrics |
| `app.js` | controls, live canvas charts, rollout inspector |
| `index.html` | layout + the Algorithm / Dynamics / About write-ups |
| `test_gradcheck.js` | finite-difference gradient check of the transformer (run with `node`) |
| `test_train.js` | end-to-end convergence test: `node test_train.js arithmetic` |

## Run locally

Static files — serve the folder over HTTP (Web Workers need a real origin):

```bash
python3 -m http.server 8000   # then open http://localhost:8000
```

Verify the engine from the command line:

```bash
node test_gradcheck.js        # GRADCHECK PASS
node test_train.js arithmetic # watch eval accuracy climb under GRPO
```

## Honest limits

The policy is a few tens of thousands of parameters trained for minutes on a CPU. It learns single-digit
arithmetic well and Countdown only partially — which is *why* the failure modes are so easy to trigger.
The dynamics are real; the scale is a teaching scale.

---

Part of the [daily-webapp](https://github.com/middesurya) series · MIT licensed · built with Claude Code.
The source is meant to be read.
