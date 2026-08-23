# CLAUDE.md — build patterns & pitfalls (daily-webapp series)

Accumulated learnings for autonomous daily-webapp builds. Read before starting.

## Idea selection
- **Always** pull the full GitHub profile first and map covered topics. This series is a portfolio of in-browser AI/ML **labs**; the win is a *fresh, narrow, scientifically rigorous* topic, computed for real in the browser — never a duplicate.
- Ground the pick in current X / Bay Area AI trends. 2026 theme: **inference efficiency** (KV compression, hybrid attention/SSM, linear attention).
- Prefer topics that make a *real mechanism* visible: attention maps, SVD floors, optimizer trajectories — not mock diagrams.

## Static-app rules (proven)
1. **No `fetch()`** for data — embed as JS consts or compute in-browser.
2. **No catch-all rewrites** in `vercel.json` for multi-file apps. Static HTML → `{"cleanUrls": true}` only.
3. Load JS via `<script src>` tags (browser loads directly; not `fetch`). Multiple files are fine.
4. Validate every JS file: `node -e "new Function(require('fs').readFileSync('f.js','utf8'))"`.
5. Remove dead code; a syntax error in an unused branch still breaks the file.

## JavaScript pitfalls
- Never use reserved words as identifiers (`super`, `class`, `import`…). The `new Function` check catches these.
- Seed all randomness (mulberry32 + Box–Muller) so results are deterministic and reproducible.

## Canvas / viz pitfalls
- Size canvases with `devicePixelRatio` for crisp lines; redraw on resize and **when a hidden tab becomes visible** (a canvas measured while `display:none` has width 0).
- Chart helpers must auto-range **each** axis bound independently — don't gate all four on one being undefined, or you get NaN coordinates and a blank chart.
- Cap axes for pedagogy when one series dwarfs another (e.g. MHA vs MLA cache); let lines clip off the top.

## Responsive pitfalls
- Grid/flex children default to `min-width:auto` (= content min-width). A long `<select>` option or wide table then overflows mobile. Add `.grid > * { min-width: 0 }`.
- Wrap wide tables in `overflow-x:auto`; hide non-essential header chips under ~640px.
- Verify with a headless browser at **both** a mobile (390px) and desktop viewport; assert `scrollWidth <= innerWidth`.

## Verification workflow
- Headless Chromium at `/opt/pw-browsers/chromium-*/chrome-linux/chrome` via `playwright-core`, `--no-sandbox`.
- Click through every tab; assert **0 console errors and 0 page errors**; screenshot each.
- Add a couple of numeric unit checks in Node against known-correct reference values (e.g. DeepSeek-V3 MLA = 70,272 B/token).

## Environment notes (this account)
- `gh` CLI must be installed from the binary release (apt PPAs may be unsigned/403). The skill's embedded `GH_TOKEN` may be expired — verify with `gh auth status`.
- **Vercel egress can be blocked** by org network policy (`api.vercel.com` → 403). When so, ship to GitHub and note that deploy needs an environment with Vercel egress. Never route around the proxy.
- GitHub works through the agent proxy via the MCP GitHub tools; `push_files` handles multi-file text commits within the allowed repo scope.
