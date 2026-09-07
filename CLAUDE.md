# CLAUDE.md — Daily Webapp build notes

Working memory for the autonomous daily-webapp builder. Read before each build; append durable learnings after.

## Portfolio direction (github.com/middesurya)

The series is a run of **interactive, in-browser ML/AI research "labs"**: each one lets a visitor *train or run a real cutting-edge model* client-side and *see the mechanism*, tied to a genuinely trending, narrow, scientific niche (X / Bay-Area AI). Bar: solid, novel, breakthrough — never a generic utility.

**Before choosing a topic, list the existing repos and DO NOT duplicate.** As of 2026-09 the catalogue already covers, among ~28 labs: attention variants (softmax/linear/DeltaNet/Titans, differential, delta-rule), optimizers (Muon/spectral), diffusion & flow-matching, BitNet quantization, mechanistic interpretability & circuit tracing, latent/continuous CoT, world models/JEPA, test-time training, Gaussian splatting, hyperbolic/tropical/geometric-algebra nets, emergent communication, assembly theory, alignment/reward-hacking, protein LMs, memristive/neuromorphic, thermodynamics of training, criticality/CA.

- **2026-09-07 — GRPO-Zero Lab**: reasoning RL (RLVR / GRPO, the DeepSeek-R1 recipe). Trains a real tiny transformer with group-relative, critic-free policy optimization on the Countdown game. Fills the biggest gap in the catalogue: RL post-training.

Uncovered future niches worth considering: MoE routing/load-balancing, speculative decoding, selective SSM (Mamba) scan, GSPO/DPO variants, KV-cache/attention-sink inference.

## Hard-won engineering lessons

### In-browser ML training
- Ship the **ML core as a Node-importable module first**; gradient-check it (numerical vs. analytic, rel err < 1e-3) and confirm convergence in Node **before** touching UI. Every convergence bug is 10× cheaper to find headless.
- A **matrix autograd with backward closures** (`reg(out, ()=>{…})`) is enough to build a correct transformer in vanilla JS. Single-head attention keeps the backward math tractable.
- **Position-embedding length silently produces NaN.** Size `maxlen` from the actual max sequence length, computed — never a guessed constant. OOB reads → NaN with no thrown error.
- **Clamp every `exp`** in RL losses (PPO ratio, KL k3) to `[-20,20]`; policy shifts overflow to Inf/NaN otherwise.
- For RL: freeze the KL **reference** at init only if the ref is meaningful; a *random* init ref pulls the policy toward noise — use a **periodic trust-region refresh** (`ref ← policy` every ~20 steps).
- **Entropy bonus** is the anti-collapse knob; without it a policy over-optimizes into overconfidence and greedy accuracy *drops*.
- **Constrained decoding** (mask logits to the valid grammar per position) hugely speeds from-scratch RL while leaving the real reasoning to learn.
- Run **one training step per `setTimeout(…,0)`** to keep the UI responsive; charts repaint between steps. No Web Worker needed at ~40k params.
- Be **honest about scope** in-app and README: these are toys; the value is seeing the mechanism, not the score.

### Static-app / build hygiene (still true)
1. Never `fetch()` for data in static apps — embed inline. (Loading sibling `<script src>` files is fine and is NOT fetch.)
2. Static multi-file app → `vercel.json` = `{"cleanUrls": true}` only. Never a catch-all rewrite.
3. Validate JS before commit: `node --check file.js` and `new Function(src)`.
4. Remove dead code; a syntax error in an unused block breaks everything.

### Testing in this environment
- Pre-installed Chromium lives at `/opt/pw-browsers/chromium-1194/chrome-linux/chrome`; Playwright is global under `/opt/node22/lib/node_modules`. Launch with `--no-sandbox`. Fastest way to prove a live-training app drives the DOM with **no console errors**.
- Serve locally with a tiny Node http server; drive with Playwright; assert stats update + zero `pageerror`.

### GitHub / deploy under a scoped session
- Some sessions are **network-scoped to a single repo** via the agent proxy (all of `api.github.com` returns a scoping error, and Vercel's Node-`fetch` may fail through the proxy). In that case: **commit into the current repo on the designated branch and push** — do not try to create a new per-day repo. Deploy to Vercel is best-effort; note it if blocked.
