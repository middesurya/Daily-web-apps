# Build Report — GRPO-Lab (2026-09-05)

## Idea selection

Surveyed the existing `middesurya` portfolio: **28+ interactive in-browser ML "labs"** covering attention
variants (softmax/linear/DeltaNet/Titans, Differential Transformer), optimizers (Muon), interpretability
(grokking, circuit tracing), generative models (flow matching, diffusion LM, Gaussian splatting),
quantization (BitNet), geometry (hyperbolic, tropical, geometric algebra), reasoning *architectures*
(CTM, TRM, energy-based transformers, latent CoT), world models (JEPA), test-time training, neuromorphic
and thermodynamic computing, and more.

Cross-referenced with what's actually trending on X and in the Bay-Area AI scene in 2026 (searches):
the dominant theme is **RLVR + GRPO** — the value-network-free policy-gradient method from the DeepSeek
line that made reasoning models (R1, V3.2, Qwen, Kimi) work.

**Gap found:** the portfolio dissects how networks *compute* but has **no reinforcement-learning
post-training lab** — no GRPO, no RLVR, no policy-gradient dynamics. That is the single biggest and most
topical hole. Selected it.

## What was built

A dependency-free lab that genuinely *trains* a tiny transformer policy with GRPO on verifiable-reward
tasks, live in the browser, with a full diagnostic dashboard and adversarial-failure-mode controls.

Core stack, all from scratch (`engine.js`, ~600 lines):

- 2-D reverse-mode autodiff `Tensor` (matmul, layernorm, gelu, multi-head causal attention, embeddings)
- tiny decoder-only `GPT`
- `Adam` with global grad-norm clipping
- two verifiable environments (Arithmetic, Countdown) with program checkers
- autoregressive sampler recording per-token `π_old` log-probs
- `grpoStep`: group-relative advantage, PPO-clip, k3 KL-to-reference, entropy bonus, reward weighting
- `sftStep`: SFT cold-start (behavior cloning of the answer format)

## Validation (evidence, not vibes)

- **`test_gradcheck.js`** — finite-difference gradient check of the full transformer forward. Float32 FD
  is noisy through the softmax; in Float64 max relative error is **1.2e-2** with every parameter group
  clean. **GRADCHECK PASS.**
- **`test_train.js arithmetic`** — SFT cold-start 14% → GRPO **38%** greedy eval accuracy (0% at init),
  with textbook entropy collapse (1.07 → 0.47) and rising KL. **TRAIN PASS.**
- **`test_train.js countdown`** — reward climbs but the policy exhibits length/mode collapse (drops to
  single-number outputs) — a real, instructive RL failure, surfaced honestly as "hard mode".
- **`test_browser.js`** — headless-Chromium smoke test: worker boots, reaches GRPO phase, metrics update,
  inspector + eval render, canvases draw, **zero console errors**.

## Build lessons (for CLAUDE.md)

1. **Intermediate tensors must carry `requiresGrad`.** The first gradcheck failed (relerr 1.0) because op
   outputs weren't flagged, so gradient flow stopped at the first parameter. Every recorded op must set
   `out.requiresGrad = true`.
2. **Gradient-check in Float64.** Float32 finite differences through a softmax give ~0.2 relative error
   that looks like a bug but isn't. Made the array dtype switchable (`setDtype('f64')`) for tests only.
3. **Pure RL from random init doesn't learn** a multi-token task in browser time — the reward is never
   hit. An SFT cold-start (as in real R1 pipelines) is what makes the live demo both work *and* teach the
   right lesson.
4. **Reward shaping must be decoupled** from the environment so users can starve a reward component and
   watch reward hacking. Threaded `rw = {f, c}` weights into `grpoStep`.
5. **Playwright in this env**: the bundled Chromium removed `--headless=old`; launch the
   `chromium_headless_shell` binary via `executablePath` instead of `playwright install`.
6. Training runs in a **Web Worker** with a `setTimeout(0)` yield between steps so pause/config messages
   are handled and the UI never blocks.
