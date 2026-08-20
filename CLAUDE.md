# Daily-web-apps — build notes for future runs

This repository is the **Cowork-side branch home** for scheduled daily-webapp builds. Each build lives in its own subfolder `daily-webapp-YYYY-MM-DD-<name>/`.

## Session environment constraints (learned 2026-08-20)

The remote execution environment is **repo-scoped** to `middesurya/daily-web-apps`:

- **New GitHub repo creation is blocked** (`403` from the proxy on `/user/repos`). The skill's "Phase 5: Publish → `gh repo create middesurya/daily-webapp-...`" **cannot run** in this environment.
- **`api.vercel.com` is not on the proxy allowlist** (`403 CONNECT`). `vercel deploy` **cannot run** here either.

The only ship path from this session is:
1. Commit the new `daily-webapp-YYYY-MM-DD-<name>/` subfolder to the **designated branch** the run was assigned.
2. `git push -u origin <branch>` (this works — the proxy allows this repo).
3. **Ask the user (via PushNotification)** to create the public repo and Vercel deploy themselves, or to grant a broader scope in a follow-up session.

Do **not** waste cycles retrying `curl https://api.github.com/user/repos` or `vercel --prod` — the proxy denials are policy, not transient.

## Idea-selection rule

Before writing a line of code, **read `middesurya`'s existing repo list** with `mcp__github__search_repositories query="user:middesurya"`. There are ~100+ repos in the `daily-webapp-*` series covering interpretability, architectures, optimizers, generative models, RLHF/alignment, physics-of-ML, etc. Do **not** ship anything that overlaps — the user explicitly asks for narrower, more scientific, breakthrough niches.

Good niches (2026-08 vintage): the actual RL algorithms behind reasoning models (GRPO ✓ shipped in `-grpolab`), test-time compute search variants, agentic RL, data-efficient continual learning, mechanistic-interp of tools/agents, alignment attacks on specific new failure modes, hardware co-design (spiking, analog).

Bad niches: yet another "lab" for a topic that's already labbed (mech interp generic, transformer variants, alignment generic, dynamical systems).

## Build patterns that worked

- **Single `index.html` with everything inlined** (CSS + JS + data) — no `fetch`, no CDN, no font network calls. Vercel `vercel.json` is just `{"cleanUrls": true}`.
- **From-scratch reverse-mode autodiff on Float64Array** — small MLPs (≤ 32 hidden) train in seconds in a browser tab.
- **On-load gradient check** printed as a badge — "trust me" → "I can see it."
- **Validate JS syntax** with `node -e 'new Function(script)'` before commit. Do this after every non-trivial edit; catches missing brackets/quotes that break the whole app silently.
- **Report the honest metric.** If all algorithms hit 100% eventually, don't fake a gap — measure jitter/stability and report that. Users can smell hype.

## Build patterns that broke

- **CSS typos** (e.g. `background:#0a10200;` — 5-digit hex, invalid; `background:#1a2embed;` — never used vendor prefix). Silently no-op. Grep the CSS block for hex colors before commit.
- **Unmatched parentheses in `appendChild` chains** — e.g. `appendChild(el("h3", null, 'x')` (missing `)`). JS syntax check catches it.
- **`Date.now()`/`Math.random()` in Workflow scripts** throw — not relevant to the app itself but relevant to any Workflow orchestration.

## Verification checklist before push

- [ ] `node -e 'new Function(script)'` on every `<script>` block — no syntax errors.
- [ ] Any autodiff engine ships a gradient check ≤ 1e-4 max relative error; **print it in the UI**.
- [ ] End-to-end smoke run in Node (extract the compute core, seed RNG, verify the model actually learns).
- [ ] `README.md`, `SPEC.md`, `BUILD_REPORT.md`, `LICENSE` (MIT) all present.
- [ ] `vercel.json` = `{"cleanUrls": true}`.

## Directory index

- `daily-webapp-2026-05-31-mechinterplab/` — Mechanistic Interpretability Laboratory (6 modules, hand-written tensor autodiff).
- `daily-webapp-2026-08-20-grpolab/` — GRPOLab: real GRPO (Group Relative Policy Optimization) reasoning-RL laboratory. 6 modules, gradient-checked autodiff, live GRPO training on a verifiable MDP.
