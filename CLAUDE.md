# Daily Web Apps — build log & learnings

A daily series of **from-scratch, zero-dependency AI science labs** — each a single `index.html`
that does *real computation* (trains real models in the browser), not a mockup.

## Builds so far (do NOT repeat these niches)

| Date | Repo/dir | Niche | Core mechanism |
|------|----------|-------|----------------|
| 2026-05-31 | `daily-webapp-2026-05-31-mechinterplab` | Mechanistic interpretability of **autoregressive** transformers | in-browser training; SAEs, induction heads, causal tracing, attribution graphs, logit lens & steering |
| 2026-07-22 | `daily-webapp-2026-07-22-diffusiontext` | **Diffusion** language models (non-autoregressive) | in-browser training; absorbing-state masking, MaskGIT confidence-ordered parallel unmasking, NFE test-time-compute scaling, any-order infilling |

## Standing quality bar

- Single self-contained `index.html`, **0 dependencies**, dark scientific UI.
- **Real computation, verified offline first.** Write a headless `engine_test.js` in Node that trains
  the model and prints a metrics curve *before* building any UI. If the math is right offline, the
  browser port is just wiring.
- Then a Playwright smoke test of the real page (Chromium at
  `/opt/pw-browsers/chromium-1194/chrome-linux/chrome`) — require **0 console errors**.

## Hard-won pitfalls

1. No `fetch()` in static apps — embed/generate data inline as JS.
2. Static-HTML `vercel.json` = `{"cleanUrls": true}` only. No catch-all rewrites.
3. `node --check` the extracted `<script>` before every commit.
4. Delete dead code — a stray unused function with a typo silently breaks everything.
5. When the last build owns an AI sub-niche, pick the **architecturally-opposite** trending topic
   (autoregressive → diffusion) to maximize novelty while reusing the same template.

## Environment notes (Claude Code on the web)

- The agent proxy scopes GitHub to the session repo, so `gh repo create` per day and non-repo API
  calls fail; commit builds into this repo on the designated branch instead.
- Outbound Vercel API was blocked in-session — apps are static and deploy-ready via `vercel --prod`
  or any static host, but the deploy step may need to run outside the sandbox.
