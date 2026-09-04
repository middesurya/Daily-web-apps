# CLAUDE.md — build learnings (RLVRLab)

Patterns and pitfalls captured from this build, for future daily webapps.

## Patterns that worked
- **Real compute beats animation.** A from-scratch RL trainer (manual MLP backprop, GRPO,
  advantages, KL, entropy) runs fine client-side and is far more convincing than faked curves.
- **Validate the ML core in Node before touching the UI.** `global.window={}` + `require` the
  engine file, then sweep seeds/hyperparameters. Caught every reliability problem early.
- **Pick a task that reliably learns in seconds.** For a shipped demo, reliability across seeds
  matters more than richness. A 2-action learned-halting task > a hard 11-action task that needs
  an SFT warmstart.
- Classic `<script src>` (not ES modules) for multi-file static apps — no `fetch`, no CORS.
- Deterministic seeded RNG everywhere → reproducible, debuggable.

## Pitfalls hit (and fixed)
- Dual-axis canvas charts: scan data for `max` even when `min` is pinned, or labels render `NaN`.
- Signed bars need a zero baseline (up/down), else negatives grow upward and read backwards.
- Greedy metrics can be trivially solved by a zero-init argmax → report a smoothed **sampled**
  metric to show honest learning from ~random.
- Advantage/variance demos need a *lightly* trained policy (a fully trained one gives identical
  rewards → zero gradient → looks broken).
- Sparse binary reward + entropy collapse is a real wall: an exact-gradient entropy bonus is the
  load-bearing fix.

## Verification checklist
- `node -e "new Function(fs.readFileSync(f))"` for every JS file.
- Playwright over the pre-installed Chromium (`/opt/pw-browsers/chromium-*/chrome-linux/chrome`,
  `--no-sandbox`): click through every view, assert **zero** console/page errors, screenshot
  desktop + mobile + light theme.
- Static `vercel.json`: `{"cleanUrls": true}` only.
