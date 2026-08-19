# CLAUDE.md — Daily Webapp build memory

Patterns and pitfalls learned across daily builds. Read before starting a build.

## Idea selection
- **Audit github.com/middesurya first** (search `user:middesurya`, 100+ repos).
  The corpus is deep in ML/physics-of-ML interactive "labs." Do NOT rebuild a
  topic already covered (interp, superposition, SAE, TTT, Mamba, Muon, KAN,
  flow matching, diffusion-LM, BitNet, Hopfield, spiking, QEC, many math labs).
- Ground novelty in *current* trends (WebSearch, Aug-2026): pick the freshest
  Bay-Area/X architecture story that is genuinely absent from the corpus.
- Favor topics with 2–4 *distinct, teachable mechanisms* so modules don't
  overlap.

## Building "lab" apps (the house style)
- Single-page, **zero dependencies**, everything computes in-browser on a
  hand-written autodiff engine (`nn.js`). No fetch(), no CDN, no WebGL.
- Embed all data inline as JS; keep models tiny (2–30 units) so training is
  instant and the mechanism stays visible.
- `vercel.json` = `{"cleanUrls": true}` for static multi-file apps. Never use
  catch-all rewrites.

## Autodiff engine gotchas
- A `backward()` that hard-codes the loss seed (`grad[0]=1`) silently breaks
  BCE-with-logits and any case where you seed the output gradient yourself.
  Provide a `backwardSeeded()` variant. **Symptom: model stuck exactly at
  chance (0.5).**
- Always gradient-check against finite differences before building on the
  engine (`(L(w+e)-L(w-e))/2e` vs analytic grad; expect < 1e-4). Surface the
  check in the UI as a self-test.

## Validate the SCIENCE before the UI
- Run the headline claim as an offline Node experiment first. If "X improves Y"
  shows **no effect**, suspect the *task design*, not just hyperparameters.
  Example: multi-timescale/continual-learning benefits vanish if later tasks
  *contradict* earlier ones (rotating decision boundaries) — no shared model
  can retain. Use tasks where old knowledge can *accumulate* (e.g. a consistent
  target curve revealed slice-by-slice).
- Prefer the **stable** form of a mechanism: literal "update every C steps"
  (periodic full-strength) diverges on stale gradients (losses → 1e38); the
  smooth equivalent (per-unit learning-rate scaling) shows the same principle
  without blowing up.
- Report numbers honestly (avg over seeds), and label the app an educational
  reconstruction, not a reproduction of the paper's large-scale benchmarks.

## Testing before ship
- Syntax: `node -e "new Function(require('fs').readFileSync('file.js','utf8'))"`.
- End-to-end in headless Chromium (Playwright is at
  `/opt/node22/lib/node_modules/playwright`; browser binary at
  `/opt/pw-browsers/chromium-1194/chrome-linux/chrome`, launch with
  `--no-sandbox`). Serve with `python3 -m http.server`, click every module,
  assert **0 console errors**, and review screenshots.
- Add an SVG data-URI favicon to avoid a 404 in the console.

## Auth / publish
- `gh auth status` can report the PAT invalid while `gh api user` still works —
  trust the API call. Use HTTPS git remotes.
- Every `vercel` command needs `--token "$VERCEL_TOKEN"`; deploy with
  `vercel --yes --prod --token "$VERCEL_TOKEN"`.
- Repo naming: `middesurya/daily-webapp-YYYY-MM-DD-[short-name]`, MIT, public,
  topics `daily-webapp ai-built claude-code`.

## Builds so far
- 2026-05-31 mechinterplab — mechanistic interpretability
- 2026-08-19 nestedlearninglab — Nested Learning (optimizer-as-memory, CMS,
  Hope cell, nested meta-optimization)
