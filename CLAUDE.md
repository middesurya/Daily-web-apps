# CLAUDE.md — Daily Webapp build notes

Learnings accumulated across daily webapp builds. Read before starting a new one.

## Repo layout

Each build lives in its own subdirectory: `daily-webapp-YYYY-MM-DD-<short-name>/` containing `index.html`, `README.md`, `vercel.json` (and optional `BUILD_REPORT.md`). Keep builds self-contained.

## Idea selection

- **Check the existing `github.com/middesurya` profile first.** The catalog is large (80+ interactive AI/ML "*Lab" research labs). Do not rebuild an existing topic.
- Aim for **narrow, breakthrough, currently-trending** niches. Use web search to confirm the topic is live *this* month before committing.
- The house style is: an interactive, dependency-free, single-file lab that lets you *run a real mechanism* and watch a phenomenon — not a toy or a static explainer.

## Build rules (static HTML labs)

1. **No `fetch()` for data.** Embed everything inline as JS variables/constants.
2. **`vercel.json` = `{ "cleanUrls": true, "trailingSlash": false }`** plus security headers. No catch-all rewrites for multi-file apps.
3. **Validate JS before committing:** `node -e "new Function(fs.readFileSync('index.html','utf8').match(/<script>([\s\S]*?)<\/script>/)[1])"`.
4. **Remove dead code.** A syntax error in an unused function silently breaks the whole script.
5. Single `<script>` tag, `"use strict"`, lazy-init modules on tab switch so a bug in one tab doesn't blank the page.
6. Deterministic RNG (`mulberry32` + Box–Muller) so every run is reproducible and screenshots are stable.

## Verify the SCIENCE, not just the syntax  ← most important

- **Extract the core math into Node and test every quantitative claim before building the UI around it.** Multiple times a "textbook" advantage did not appear in the untrained / fixed-random-feature regime. Ship the phenomenon that *actually* reproduces, and be honest in the copy about the regime.
- Example (DeltaNetLab): "delta rule beats additive at associative recall" is **false** for untrained fixed keys — additive was ahead. The real, reproducible delta win is **in-context overwriting/rebinding** (answer = latest value). Pivoted the whole module to that.
- **Decode/accuracy metrics can hide failures.** If you decode by argmax against only the correct-answer set, a blended/garbage readout can still land on the right answer. Decode against a **shared vocabulary** of distractors so wrong readouts are actually penalized.
- Prefer forward-only exact computations over fragile train-to-convergence loops — they're robust and the numbers are trustworthy. If you claim two algorithms are equivalent, **compute both and print `max|Δ|`** (should be ~1e-16).

## Browser verification (Chromium is pre-installed)

- Install Playwright in the scratchpad (`npm i playwright`), launch with `executablePath:'/opt/pw-browsers/chromium-1194/chrome-linux/chrome'`.
- Drive **every tab** at desktop (1280) and mobile (390). Assert **zero** `pageerror`/console errors, read back computed stat elements to confirm they populate, and screenshot for a visual pass.
- **Mobile horizontal overflow:** measure `documentElement.scrollWidth - clientWidth` per tab; must be 0. Common culprit: header elements with `margin-left:auto` + `white-space:nowrap`. Hide/wrap them under a `@media(max-width:600px)` rule and set `html,body{overflow-x:hidden}` as a safety net. Wrap wide tables/canvases/equations in `overflow-x:auto` containers (never let the body scroll sideways).

## UI conventions that have worked

- Dark, monospace-accented "lab" aesthetic; sticky header with tab nav; cards with controls on one side and a canvas/plot on the other (`.side` grid that collapses to one column under 860px).
- Canvas charts: draw gridlines + axis labels + a legend; add a dashed reference line (chance level, capacity `d`, LS optimum, etc.) — it makes the result legible.
- Put the honest caveat in a `.note`. Users trust a lab that says "there is no universal winner" more than one that fakes a clean victory.

## Scope / publishing

- GitHub access may be scoped to this repo only. When it is, **commit builds into this repo on the designated branch** — do not create separate external repos.
- Push with `git push -u origin <branch>`; retry network failures with exponential backoff.
