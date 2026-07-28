# CLAUDE.md — Daily Webapp build notes

Patterns and pitfalls accumulated while building daily webapps. Read before starting a new build.

## Profile context (github.com/middesurya)
- 100+ repos. The signature franchise is `daily-webapp-YYYY-MM-DD-*lab`: dependency-free, single-page,
  interactive **scientific labs that train a real model in-browser**, each tied to a named recent arXiv paper
  ("train a real X in your browser"). Recent: diffattnlab, ctmlab, tinyrecurselab, groklab, ebtlab, bitnetlab…
- **Do not duplicate topics.** Nearly every *architecture* is covered. Look for *gaps*: e.g. training
  *algorithms* / *phenomena* rather than architectures. (2026-07-28: shipped GRPOLab — RL-for-reasoning / GRPO /
  R1-Zero — a clear gap.)
- The format (in-browser trainable lab, 6 modules, cites papers, MIT, 0 deps) is the franchise. Keep it;
  innovate on the *topic*.

## Environment
- GitHub MCP access may be **scoped to one repo** (e.g. `middesurya/daily-web-apps`). If so, `create_repository`
  and cross-repo calls are denied — build into the allowed repo on the designated branch instead of making a new
  per-day repo. `gh` CLI is often **not installed** and cannot be (no sudo in some sessions).
- Playwright/Chromium is preinstalled: engine at `/opt/pw-browsers/chromium_headless_shell-*/chrome-linux/headless_shell`,
  module at `/opt/node22/lib/node_modules/playwright`. Use it to smoke-test the page for console errors + behavior.

## "Train a real model in-browser" — hard-won lessons
- **Validate convergence in Node BEFORE writing any UI.** The "real model" claim is load-bearing; prove it trains.
- A **from-scratch policy under sparse RL barely learns.** Make correctness *vary* early (e.g. constrain the label
  space) or there is no gradient signal.
- **Format/shaping bonuses become local optima** the model farms instead of solving the task. Prefer a single
  verifiable reward.
- **Sequence-level RL erodes structural tokens (EOS).** A short **supervised format-only pretraining** ("base
  model") + a **KL anchor** to it keeps structure intact and is faithful to how R1-Zero works. This turned a
  non-converging demo into base≈chance → RL≈80%.
- **Entropy bonus** (full-logits gradient) prevents premature collapse; keep it small (~0.005).
- Browser V8 vs Node V8 differ in `Math.exp/tanh` by ~1 ULP → **stochastic training trajectories diverge**
  between them. Don't expect identical final numbers; give convergence **headroom** (extra steps) so the browser
  run still lands well.
- Keep training **non-blocking**: run steps in a `while (perf.now()-t0 < budgetMs)` loop per `setTimeout(0)` tick.
- Display **varied near-greedy rollouts**, not one temp-1.0 exploration group — otherwise a well-trained policy
  can *look* wrong in the sample panel.

## Build hygiene (from prior builds, still true)
1. Never `fetch()` in a static app — embed data inline.
2. `vercel.json` for static multi-file: `{"cleanUrls": true}` only. No catch-all rewrites.
3. Validate JS before commit: `node -e "new Function(require('fs').readFileSync('x.js','utf8'))"`.
4. Remove dead code. Multi-file static apps: plain `<script src>` tags, all local.
5. Canvas charts beat pulling in a chart lib when you want 0 dependencies.
