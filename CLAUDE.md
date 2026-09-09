# Daily Webapp Builds — repo notes for Claude

This repo is a **collection** of daily-webapp builds (one folder per build,
`daily-webapp-YYYY-MM-DD-<name>/`). Each is a self-contained static app.

## Environment constraints (remote Claude Code sessions)

The outbound egress policy in these sessions **blocks some hosts with 403**.
Confirmed blocked as of 2026-09-09 (via `curl "$HTTPS_PROXY/__agentproxy/status"`):

- `api.vercel.com` → **Vercel deploy fails** ("fetch failed"). Do not plan on
  `vercel --prod`; treat live Vercel deploy as optional / out-of-band.
- `cli.github.com` → **`gh` CLI cannot be installed** (keyring download 403).
  Use **git over HTTPS** (remote already uses `https://github.com/...` with
  `$GH_TOKEN`) and the **GitHub MCP tools** instead of `gh`.

`github.com` (git push) and package registries (npm/pypi) **are** allowed.
Never disable TLS or unset `HTTPS_PROXY`; never retry a 403 policy denial.

## Shipping flow that works here

1. Build the app in `daily-webapp-YYYY-MM-DD-<name>/`.
2. Validate: `node -e "new Function(script)"` on every inline `<script>`, then a
   headless Chromium (Playwright at `/opt/pw-browsers`, `--no-sandbox`)
   click-through of every tab checking for console/page errors.
3. `git add -A && git commit && git push -u origin <designated-branch>`
   (retry with exponential backoff on network errors only).

## Build patterns that have worked well

- **Single-file static HTML** with a lazy-init **module registry** + a **seeded
  PRNG** (mulberry32): one file to validate, trivial to smoke-test, no
  multi-file rewrite/rewrites-in-vercel.json pitfalls.
- `vercel.json` for static apps is just `{"cleanUrls": true}`.
- Embed all data inline as JS; never `fetch()` in a static app.
- Canvas for charts keeps it dependency-free and fast.

## Portfolio positioning

The corpus (~70 labs) densely covers ML **architectures & math**. Higher-value
niches now are adjacent, under-covered angles — e.g. **inference systems**
(KVCacheLab, 2026-09-09). Always audit `github.com/middesurya` before choosing a
topic to avoid duplication.
