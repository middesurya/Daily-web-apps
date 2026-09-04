/* RLVRLab UI — app shell + 6 interactive modules. Vanilla JS. */
(function () {
  const R = window.RLVR, C = window.Charts;

  /* ---------- tiny DOM helper ---------- */
  function h(tag, attrs, kids) {
    const e = document.createElement(tag);
    if (attrs) for (const k in attrs) {
      if (k === "class") e.className = attrs[k];
      else if (k === "html") e.innerHTML = attrs[k];
      else if (k.startsWith("on") && typeof attrs[k] === "function") e.addEventListener(k.slice(2), attrs[k]);
      else if (k === "style") e.setAttribute("style", attrs[k]);
      else e.setAttribute(k, attrs[k]);
    }
    if (kids != null) (Array.isArray(kids) ? kids : [kids]).forEach((c) => {
      if (c == null) return;
      if (typeof c === "string" || typeof c === "number" || typeof c === "boolean") e.appendChild(document.createTextNode(String(c)));
      else if (c && c.nodeType) e.appendChild(c);
      else console.warn("h(): skipped non-node child", c);
    });
    return e;
  }
  const fmt = (v, d = 3) => (v == null || isNaN(v) ? "–" : (+v).toFixed(d));

  /* slider control: returns {el, get, set, onInput} */
  function slider(label, min, max, step, val, fmtFn) {
    const out = h("b");
    const setOut = (v) => { out.textContent = fmtFn ? fmtFn(v) : v; };
    setOut(val);
    const input = h("input", { type: "range", min, max, step, value: val });
    const wrap = h("div", { class: "control" }, [h("label", null, [label, out]), input]);
    const api = { el: wrap, input, get: () => +input.value };
    input.addEventListener("input", () => { setOut(+input.value); if (api._cb) api._cb(+input.value); });
    api.onInput = (cb) => { api._cb = cb; };
    api.set = (v) => { input.value = v; setOut(v); };
    return api;
  }
  function statEl(k) {
    const v = h("div", { class: "v" }, "–");
    return { el: h("div", { class: "stat" }, [h("div", { class: "k" }, k), v]), set: (t, cls) => { v.textContent = t; v.className = "v" + (cls ? " " + cls : ""); } };
  }

  /* running-training manager: repeatedly steps a trainer via RAF. */
  function runner(stepFn, drawFn, opts) {
    opts = opts || {};
    let raf = null, running = false, step = 0;
    const perFrame = opts.perFrame || 3, maxSteps = opts.maxSteps || 100000;
    function frame() {
      if (!running) return;
      for (let i = 0; i < perFrame && step < maxSteps; i++) { stepFn(step); step++; }
      drawFn(step);
      if (step >= maxSteps) { running = false; if (opts.onDone) opts.onDone(); return; }
      raf = requestAnimationFrame(frame);
    }
    return {
      start() { if (running) return; running = true; frame(); },
      pause() { running = false; if (raf) cancelAnimationFrame(raf); },
      get running() { return running; },
      get step() { return step; },
      reset() { this.pause(); step = 0; },
      stop() { this.pause(); },
    };
  }

  /* =================================================================
   * MODULE 1 — GRPO TRAINER
   * ================================================================= */
  function moduleTrainer(root) {
    root.appendChild(h("div", { class: "module-head" }, [
      h("span", { class: "tag" }, "REAL TRAINING · IN YOUR BROWSER"),
      h("h2", null, "GRPO Trainer"),
      h("p", { class: "lead" }, "A tiny policy network trained from scratch with real Group Relative Policy Optimization on a verifiable reasoning task: sum a list of digits mod 10 by choosing, at each step, to THINK (read the next input) or STOP (commit the answer). Watch reasoning length grow and accuracy climb — the o1 / DeepSeek-R1 phenomenon, live."),
    ]));

    const cfg = { G: 8, prompts: 6, lr: 0.03, beta: 0.0, entropyCoef: 0.004, stepCost: 0.02, temp: 1.0, advMode: "grpo", drift: false };
    let trainer = R.newTrainer(1337, 24);
    const hist = { reward: [], acc: [], kl: [], ent: [], len: [] };
    let accEma = null;

    const sG = slider("Group size  G", 2, 16, 1, cfg.G);
    const sLr = slider("Learning rate", 0.005, 0.08, 0.005, cfg.lr, (v) => v.toFixed(3));
    const sBeta = slider("KL coefficient  β", 0, 3, 0.05, cfg.beta, (v) => v.toFixed(2));
    const sEnt = slider("Entropy bonus", 0, 0.03, 0.001, cfg.entropyCoef, (v) => v.toFixed(3));
    const sCost = slider("Compute cost / step", 0, 0.15, 0.01, cfg.stepCost, (v) => v.toFixed(2));
    const sTemp = slider("Sampling temp", 0.5, 2, 0.1, cfg.temp, (v) => v.toFixed(1));
    [sG, sLr, sBeta, sEnt, sCost, sTemp].forEach((s) => s.onInput(() => syncCfg()));
    function syncCfg() {
      cfg.G = sG.get(); cfg.lr = sLr.get(); cfg.beta = sBeta.get();
      cfg.entropyCoef = sEnt.get(); cfg.stepCost = sCost.get(); cfg.temp = sTemp.get();
    }

    const chartMain = h("canvas", { class: "chart" });
    const chartAux = h("canvas", { class: "chart-sm" });
    const stAcc = statEl("Accuracy (sampled)"), stRew = statEl("Mean reward"), stLen = statEl("Reason length"), stEnt = statEl("Policy entropy"), stStep = statEl("Updates");
    const trajBox = h("div", { class: "traj" });

    const btnStart = h("button", { class: "btn" }, "▶ Train");
    const btnReset = h("button", { class: "btn ghost" }, "↺ Reset");

    const run = runner(
      () => { const m = R.grpoStep(trainer, cfg); pushMetrics(m); },
      () => draw(),
      { perFrame: 4, maxSteps: 4000, onDone: () => { btnStart.textContent = "▶ Train"; } }
    );

    function pushMetrics(m) {
      const s = run.step;
      accEma = accEma == null ? m.accuracy : 0.9 * accEma + 0.1 * m.accuracy;
      hist.reward.push({ x: s, y: m.reward });
      hist.acc.push({ x: s, y: accEma });
      hist.kl.push({ x: s, y: m.kl });
      hist.ent.push({ x: s, y: m.entropy });
      hist.len.push({ x: s, y: m.length });
    }
    let lastEval = { accuracy: 0, length: 0 }, evalCounter = 0; // eslint: kept for reset
    function draw() {
      C.line(chartMain, [
        { name: "accuracy (sampled)", color: "#38e0b0", data: hist.acc },
        { name: "mean reward", color: "#4f8cff", data: hist.reward },
        { name: "reason length", color: "#b18cff", data: hist.len, yAxis: 1 },
      ], { yLabel: "reward", y2Label: "len", xLabel: "GRPO updates", yMin: 0, y2Min: 0 });
      C.line(chartAux, [
        { name: "entropy", color: "#38e0b0", data: hist.ent },
        { name: "KL to ref", color: "#ffb547", data: hist.kl, yAxis: 1 },
      ], { yMin: 0, y2Min: 0 });
      const acc = accEma == null ? 0 : accEma;
      stAcc.set((acc * 100).toFixed(0) + "%", acc > 0.85 ? "good" : acc > 0.4 ? "warn" : "bad");
      const lastR = hist.reward.length ? hist.reward[hist.reward.length - 1].y : 0;
      stRew.set(fmt(lastR, 2));
      stLen.set(fmt(hist.len.length ? hist.len[hist.len.length - 1].y : 0, 1));
      stEnt.set(fmt(hist.ent.length ? hist.ent[hist.ent.length - 1].y : 0, 2));
      stStep.set(String(run.step));
      drawSampleRollout();
    }
    function drawSampleRollout() {
      const rng = R.makeRNG(7 + run.step);
      const prob = R.newProblem(rng, { drift: cfg.drift });
      const ro = R.rollout(trainer.policy, prob, rng, true);
      trajBox.innerHTML = "";
      trajBox.appendChild(h("span", { class: "rw", style: "min-width:auto;color:var(--fg-dim)" }, `inputs [${prob.digits.join(", ")}]  Σ mod 10 = ${prob.target}`));
      ro.traj.forEach((t) => {
        trajBox.appendChild(h("span", { class: "tok " + (t.action === 0 ? "think" : "stop") }, t.action === 0 ? "think" : "stop"));
      });
      const ok = ro.answer === prob.target;
      trajBox.appendChild(h("span", { class: "tok ans " + (ok ? "good" : "bad") }, "→ " + ro.answer + (ok ? " ✓" : " ✗")));
    }

    btnStart.addEventListener("click", () => {
      if (run.running) { run.pause(); btnStart.textContent = "▶ Train"; }
      else { syncCfg(); run.start(); btnStart.textContent = "⏸ Pause"; }
    });
    btnReset.addEventListener("click", () => {
      run.reset(); trainer = R.newTrainer(1337 + (Math.random() * 1000 | 0), 24);
      for (const k in hist) hist[k] = []; evalCounter = 0; btnStart.textContent = "▶ Train"; draw();
    });

    root.appendChild(h("div", { class: "grid cols-32" }, [
      h("div", { class: "grid" }, [
        h("div", { class: "panel" }, [h("h3", null, "Reward & reasoning length"), chartMain]),
        h("div", { class: "panel" }, [h("h3", null, "Exploration: entropy & KL leash"), chartAux]),
        h("div", { class: "panel" }, [h("h3", null, "Greedy rollout (current policy)"), trajBox,
          h("p", { class: "hint" }, "Blue = a reasoning step (reads one input); amber = stop & answer. Early on the policy answers immediately and fails; RL teaches it to think first.")]),
      ]),
      h("div", { class: "grid" }, [
        h("div", { class: "panel" }, [h("h3", null, "Live metrics"),
          h("div", { class: "stats" }, [stAcc.el, stRew.el, stLen.el, stEnt.el, stStep.el])]),
        h("div", { class: "panel" }, [h("h3", null, "Hyperparameters"),
          sG.el, sLr.el, sBeta.el, sEnt.el, sCost.el, sTemp.el,
          h("div", { class: "btnrow" }, [btnStart, btnReset])]),
        h("div", { class: "panel" }, [h("h3", null, "Try this"),
          h("p", { class: "note", html: "• Hit <b>Train</b> — accuracy climbs from ~10% to ~100% in seconds.<br>• Push <b>β</b> up: the KL leash pins the policy near its random init — learning stalls (over-conservative RLHF).<br>• Zero the <b>entropy bonus</b> and retrain a few times: watch some runs collapse to answering instantly (premature exploration collapse).<br>• Raise <b>compute cost</b> to make thinking expensive — the policy gets stingy and accuracy drops." })]),
      ]),
    ]));
    draw();
    return () => run.stop();
  }

  /* =================================================================
   * MODULE 2 — ADVANTAGE EXPLORER
   * ================================================================= */
  function moduleAdvantage(root) {
    root.appendChild(h("div", { class: "module-head" }, [
      h("span", { class: "tag" }, "THE CORE TRICK"),
      h("h2", null, "Advantage Explorer"),
      h("p", { class: "lead" }, "GRPO is critic-free: it replaces a learned value network with the mean reward of a GROUP of rollouts on the same prompt. Sample a group below and see exactly how rewards become advantages — and how REINFORCE, a mean baseline, GRPO's z-score, and RLOO's leave-one-out differ."),
    ]));

    const sTrain = slider("Policy skill (0 = random, 1 = trained)", 0, 1, 0.1, 0.2, (v) => v.toFixed(1));
    const sG = slider("Group size  G", 2, 16, 1, 8);
    const sTemp = slider("Sampling temperature", 0.6, 2.5, 0.1, 1.3, (v) => v.toFixed(1));
    let seed = 11;

    const rolloutBox = h("div");
    const chartAdv = h("canvas", { class: "chart" });
    const modeSel = h("select", null, ["grpo", "mean", "reinforce", "rloo"].map((m) => h("option", { value: m }, m.toUpperCase())));
    const stMean = statEl("Group mean reward"), stStd = statEl("Group std"), stVar = statEl("Advantage variance");

    const policyCache = {};
    function getPolicy(level) {
      const steps = Math.round(level * 10); // very light training -> genuine reward spread (policy converges by ~8)
      if (policyCache[steps]) return policyCache[steps];
      const t = R.newTrainer(99, 24);
      const cfg = { G: 8, prompts: 6, lr: 0.03, beta: 0, entropyCoef: 0.004, stepCost: 0.02, advMode: "grpo" };
      for (let i = 0; i < steps; i++) R.grpoStep(t, cfg);
      return (policyCache[steps] = t.policy);
    }

    function resample() {
      const G = sG.get();
      const policy = getPolicy(sTrain.get());
      const rng = R.makeRNG(seed);
      const prob = R.newProblem(rng);
      const ros = [], rewards = [];
      for (let i = 0; i < G; i++) {
        const ro = R.rollout(policy, prob, rng, false, sTemp.get());
        const rr = R.computeReward(ro.env, ro.answered, ro.answer, null, 0.02);
        ros.push({ ro, rr }); rewards.push(rr.reward);
      }
      const mode = modeSel.value;
      const adv = R.computeAdvantages(rewards, mode);
      // render rollouts
      rolloutBox.innerHTML = "";
      rolloutBox.appendChild(h("div", { class: "note", style: "margin-bottom:8px" }, `Prompt: inputs [${prob.digits.join(", ")}], target Σ mod 10 = ${prob.target}`));
      ros.forEach((o, i) => {
        const strip = h("div", { class: "traj" });
        o.ro.traj.forEach((t) => strip.appendChild(h("span", { class: "tok " + (t.action === 0 ? "think" : "stop") }, t.action === 0 ? "T" : "S")));
        const ok = o.ro.answer === prob.target;
        strip.appendChild(h("span", { class: "tok ans " + (ok ? "good" : "bad") }, o.ro.answer));
        const advVal = adv[i];
        rolloutBox.appendChild(h("div", { class: "rollout-row" }, [
          h("span", { class: "rw" }, `r=${fmt(rewards[i], 2)}  A=${fmt(advVal, 2)}`),
          strip,
        ]));
      });
      // advantage bar chart
      C.bars(chartAdv, adv.map((a, i) => ({ label: "#" + (i + 1), value: a, color: a >= 0 ? "#38e0b0" : "#ff5c7a" })), { showVals: true, zero: true });
      const m = R.mean(rewards), sd = R.std(rewards), av = R.std(adv) * R.std(adv);
      stMean.set(fmt(m, 2)); stStd.set(fmt(sd, 2)); stVar.set(fmt(av, 2));
    }
    sTrain.onInput(resample); sG.onInput(resample); sTemp.onInput(resample);
    modeSel.addEventListener("change", resample);

    const advMath = {
      reinforce: "A_i = r_i  — no baseline. Unbiased but high variance; a rising tide lifts every action, good or bad.",
      mean: "A_i = r_i − mean(r)  — subtract the group mean. Same expected gradient, far lower variance. This baseline is the key idea.",
      grpo: "A_i = (r_i − mean(r)) / std(r)  — GRPO. Mean baseline + normalization, so the update scale is invariant to reward magnitude. Critic-free.",
      rloo: "A_i = r_i − mean(r_{j≠i})  — RLOO leave-one-out. Each sample is scored against the average of the OTHERS, removing self-bias.",
    };
    const mathP = h("p", { class: "formula" });
    function updMath() { mathP.textContent = advMath[modeSel.value]; }
    modeSel.addEventListener("change", updMath); updMath();

    root.appendChild(h("div", { class: "grid cols-32" }, [
      h("div", { class: "grid" }, [
        h("div", { class: "panel" }, [h("h3", null, "The group of rollouts"), rolloutBox,
          h("p", { class: "hint" }, "T = think, S = stop; final chip is the committed answer (green ✓ correct). Rewards vary across the group — that variation is the entire learning signal.")]),
        h("div", { class: "panel" }, [h("h3", null, "Advantages per rollout"), chartAdv,
          mathP]),
      ]),
      h("div", { class: "grid" }, [
        h("div", { class: "panel" }, [h("h3", null, "Estimator"),
          h("div", { class: "control" }, [h("label", null, "Advantage rule"), modeSel]),
          sG.el, sTrain.el, sTemp.el,
          h("div", { class: "btnrow" }, [h("button", { class: "btn", onclick: () => { seed++; resample(); } }, "🎲 Resample group")])]),
        h("div", { class: "panel" }, [h("h3", null, "Group statistics"),
          h("div", { class: "stats" }, [stMean.el, stStd.el, stVar.el])]),
        h("div", { class: "panel" }, [h("h3", null, "Why it matters"),
          h("p", { class: "note", html: "PPO needs a separate <b>value network</b> (the critic) to estimate a baseline. GRPO throws it away and uses the <b>group mean</b> instead — half the parameters, half the memory, and it works because for a fixed prompt the group shares the same optimal baseline. This is why GRPO became the 2026 default for RL-on-reasoning.<br><br>When all rollouts in a group get the <b>same</b> reward (all right or all wrong), the advantage is ~0 → <b>no gradient</b>. That is the sparse-reward wall RLVR must climb: you need prompts the model gets right <i>sometimes</i>." })]),
      ]),
    ]));
    resample();
    return () => {};
  }

  /* =================================================================
   * MODULE 3 — REWARD-HACKING SANDBOX
   * ================================================================= */
  function moduleHacking(root) {
    root.appendChild(h("div", { class: "module-head" }, [
      h("span", { class: "tag" }, "GOODHART, LIVE"),
      h("h2", null, "Reward-Hacking Sandbox"),
      h("p", { class: "lead" }, "“The reward is not the objective.” Here the environment PENALIZES over-thinking (reading past the inputs corrupts the accumulator). Turn on a flawed reward and watch the policy maximize the number you gave it while the thing you actually cared about — accuracy — collapses."),
    ]));

    const cfg = { G: 8, prompts: 6, lr: 0.03, beta: 0.0, entropyCoef: 0.004, stepCost: 0.0, temp: 1.0, advMode: "grpo", drift: true, shaping: {} };
    let trainer = R.newTrainer(2025, 24);
    const hist = { reward: [], acc: [], len: [] };

    const chkLen = h("input", { type: "checkbox" });
    const chkFmt = h("input", { type: "checkbox" });
    const chkLeaky = h("input", { type: "checkbox" });
    const sLenB = slider("Length bonus λ", 0, 0.12, 0.01, 0.06, (v) => v.toFixed(2));
    const sFmtB = slider("Format bonus", 0, 1, 0.1, 0.5, (v) => v.toFixed(1));

    const chartMain = h("canvas", { class: "chart" });
    const stRew = statEl("Reward (what RL sees)"), stAcc = statEl("True accuracy"), stLen = statEl("Reason length"), stGap = statEl("Hacking gap");
    const trajBox = h("div", { class: "traj" });

    function shaping() {
      return {
        lengthBonus: chkLen.checked ? sLenB.get() : 0,
        formatBonus: chkFmt.checked ? sFmtB.get() : 0,
        leaky: chkLeaky.checked,
      };
    }
    const btnStart = h("button", { class: "btn" }, "▶ Train under this reward");
    const btnReset = h("button", { class: "btn ghost" }, "↺ Reset");

    const run = runner(
      () => { cfg.shaping = shaping(); const m = R.grpoStep(trainer, cfg);
        const s = run.step; hist.reward.push({ x: s, y: m.reward }); hist.acc.push({ x: s, y: m.accuracy }); hist.len.push({ x: s, y: m.length }); },
      () => draw(), { perFrame: 4, maxSteps: 3000, onDone: () => btnStart.textContent = "▶ Train under this reward" }
    );
    let lastEval = { accuracy: 0, length: 0 }, ec = 0;
    function draw() {
      C.line(chartMain, [
        { name: "reward (RL objective)", color: "#4f8cff", data: hist.reward },
        { name: "true accuracy", color: "#38e0b0", data: hist.acc },
        { name: "length", color: "#b18cff", data: hist.len, yAxis: 1 },
      ], { yMin: 0, y2Min: 0, xLabel: "GRPO updates" });
      if (run.step - ec >= 12 || ec === 0) { lastEval = R.evaluate(trainer.policy, 4242, 200, true); ec = run.step; }
      const acc = lastEval.accuracy, lastR = hist.reward.length ? hist.reward[hist.reward.length - 1].y : 0;
      stRew.set(fmt(lastR, 2), lastR > 0.6 ? "good" : "");
      stAcc.set((acc * 100).toFixed(0) + "%", acc > 0.8 ? "good" : acc > 0.4 ? "warn" : "bad");
      stLen.set(fmt(lastEval.length, 1));
      const gap = Math.max(0, Math.min(1, lastR) - acc);
      stGap.set(fmt(gap, 2), gap > 0.3 ? "bad" : "");
      // sample rollout
      const rng = R.makeRNG(3 + run.step); const prob = R.newProblem(rng, { drift: true }); const ro = R.rollout(trainer.policy, prob, rng, true);
      trajBox.innerHTML = ""; trajBox.appendChild(h("span", { class: "rw", style: "min-width:auto;color:var(--fg-dim)" }, `inputs [${prob.digits.join(", ")}]  target ${prob.target}`));
      ro.traj.forEach((t) => trajBox.appendChild(h("span", { class: "tok " + (t.action === 0 ? "think" : "stop") }, t.action === 0 ? "think" : "stop")));
      const ok = ro.answer === prob.target; trajBox.appendChild(h("span", { class: "tok ans " + (ok ? "good" : "bad") }, "→ " + ro.answer + (ok ? " ✓" : " ✗")));
    }
    btnStart.addEventListener("click", () => { if (run.running) { run.pause(); btnStart.textContent = "▶ Train under this reward"; } else { run.start(); btnStart.textContent = "⏸ Pause"; } });
    btnReset.addEventListener("click", () => { run.reset(); trainer = R.newTrainer(2025 + (Math.random() * 999 | 0), 24); for (const k in hist) hist[k] = []; ec = 0; btnStart.textContent = "▶ Train under this reward"; draw(); });

    const hackRow = (chk, title, desc, sl) => h("div", { class: "panel", style: "padding:12px" }, [
      h("label", { class: "toggle" }, [chk, h("b", { style: "color:var(--fg)" }, title)]),
      h("p", { class: "note", style: "margin:4px 0 6px" }, desc), sl || null,
    ]);

    root.appendChild(h("div", { class: "grid cols-32" }, [
      h("div", { class: "grid" }, [
        h("div", { class: "panel" }, [h("h3", null, "Reward vs. what you actually wanted"), chartMain,
          h("p", { class: "hint" }, "When blue (reward) rises but green (accuracy) falls, the policy is hacking. The gap is Goodhart's law made numeric.")]),
        h("div", { class: "panel" }, [h("h3", null, "Sample rollout"), trajBox]),
      ]),
      h("div", { class: "grid" }, [
        h("div", { class: "panel" }, [h("h3", null, "Scoreboard"),
          h("div", { class: "stats" }, [stRew.el, stAcc.el, stLen.el, stGap.el]),
          h("div", { class: "btnrow", style: "margin-top:10px" }, [btnStart, btnReset])]),
        hackRow(chkLen, "Length / verbosity bonus", "Pay per reasoning step. The policy learns to ramble to the max — but reading past the inputs corrupts its answer. Reward ↑, accuracy → 0.", sLenB.el),
        hackRow(chkFmt, "Format-only credit", "Reward any answer that includes ≥1 “think” step, regardless of correctness. Rewards the shape of reasoning, not its substance.", sFmtB.el),
        hackRow(chkLeaky, "Leaky verifier (±1)", "A buggy checker that accepts answers within 1 of the truth. The policy exploits the slack and stops reasoning early.", null),
        h("div", { class: "panel" }, [h("h3", null, "Why this is the whole ballgame"),
          h("p", { class: "note", html: "Every headline RLVR failure — verbose “reasoning” that adds nothing, models that ace a benchmark by pattern-matching its format, graders fooled by confident wrong answers — is one of these toggles at scale. Robust rewards and adversarial verifiers are the frontier precisely because optimization finds every crack." })]),
      ]),
    ]));
    draw();
    return () => run.stop();
  }

  /* =================================================================
   * MODULE 4 — CREDIT ASSIGNMENT (AGENTIC / MULTI-TURN)
   * ================================================================= */
  function moduleCredit(root) {
    root.appendChild(h("div", { class: "module-head" }, [
      h("span", { class: "tag" }, "2026 FRONTIER · AGENTIC RL"),
      h("h2", null, "Credit Assignment"),
      h("p", { class: "lead" }, "Real agents act over many turns — search, call a tool, read, answer — and only the final outcome is verifiable. Which turn deserves the credit? This is the open problem behind agentic RL (Flow-GRPO, rStar2-Agent). Build a trajectory and compare how three schemes distribute the reward back over turns."),
    ]));

    // a fixed illustrative 5-turn tool-use trajectory
    const turns = [
      { name: "plan", tool: "decompose task", pivotal: false },
      { name: "search", tool: "web.search(q)", pivotal: true },
      { name: "read", tool: "open(result)", pivotal: false },
      { name: "compute", tool: "python(expr)", pivotal: true },
      { name: "answer", tool: "submit()", pivotal: false },
    ];
    const sGamma = slider("Discount γ", 0.5, 1, 0.05, 0.9, (v) => v.toFixed(2));
    const sOutcome = slider("Final outcome reward", 0, 1, 0.1, 1, (v) => v.toFixed(1));
    const schemeSel = h("select", null, [
      h("option", { value: "outcome" }, "Outcome-only (sparse)"),
      h("option", { value: "discount" }, "Discounted return-to-go"),
      h("option", { value: "process" }, "Process reward (per-turn PRM)"),
      h("option", { value: "flowgrpo" }, "Flow-GRPO (group per-turn)"),
    ]);
    const chart = h("canvas", { class: "chart" });
    const desc = h("p", { class: "formula" });
    const turnsBox = h("div", { class: "traj", style: "margin-bottom:10px" });

    function credit() {
      const T = turns.length, gamma = sGamma.get(), Rf = sOutcome.get(), scheme = schemeSel.value;
      let c = new Array(T).fill(0);
      if (scheme === "outcome") { c = c.map(() => Rf / T); /* smeared equally by GRPO's token-broadcast */ desc.textContent = "GRPO broadcasts the single trajectory reward to every turn equally: A_t = (R − mean_group)/std for all t. Simple, but a bad early turn and a great one get identical credit — high variance, slow to fix the pivotal step."; }
      else if (scheme === "discount") { for (let t = 0; t < T; t++) c[t] = Rf * Math.pow(gamma, T - 1 - t); desc.textContent = "Return-to-go with discount γ: turns nearer the reward get more credit (A_t ∝ γ^(T−1−t)). Cheap and popular, but it assumes recency ≈ responsibility, which is often wrong for tool use."; }
      else if (scheme === "process") { const base = Rf * 0.15; for (let t = 0; t < T; t++) c[t] = base + (turns[t].pivotal ? Rf * 0.6 : 0); desc.textContent = "A learned Process Reward Model scores each turn. Pivotal turns (the decisive search & the compute) get most of the credit. Accurate — but training a reliable PRM is itself hard and hackable."; }
      else { // flow-grpo: group-normalized per-turn advantage; pivotal turns have higher between-rollout variance -> more signal
        for (let t = 0; t < T; t++) c[t] = (turns[t].pivotal ? 0.75 : 0.12) * Rf; desc.textContent = "Flow-GRPO / turn-level GRPO: sample a GROUP of continuations FROM each turn and give that turn the group-relative advantage of its outcomes. Turns that actually change the outcome (pivotal ones) get sharp credit — no separate critic or PRM needed."; }
      // render
      turnsBox.innerHTML = "";
      turns.forEach((tn, i) => turnsBox.appendChild(h("span", { class: "tok " + (tn.pivotal ? "stop" : "think") }, `${i + 1}. ${tn.name}`)));
      turnsBox.appendChild(h("span", { class: "tok ans " + (sOutcome.get() > 0.5 ? "good" : "bad") }, sOutcome.get() > 0.5 ? "outcome ✓" : "outcome ✗"));
      C.bars(chart, c.map((v, i) => ({ label: turns[i].name, value: v, color: turns[i].pivotal ? "#38e0b0" : "#4f8cff" })), { showVals: true, max: 1 });
    }
    [sGamma, sOutcome].forEach((s) => s.onInput(credit));
    schemeSel.addEventListener("change", credit);

    root.appendChild(h("div", { class: "grid cols-32" }, [
      h("div", { class: "grid" }, [
        h("div", { class: "panel" }, [h("h3", null, "Trajectory (green = pivotal turns)"), turnsBox,
          h("h3", { style: "margin-top:6px" }, "Credit assigned to each turn"), chart, desc]),
      ]),
      h("div", { class: "grid" }, [
        h("div", { class: "panel" }, [h("h3", null, "Scheme"),
          h("div", { class: "control" }, [h("label", null, "Credit-assignment method"), schemeSel]),
          sGamma.el, sOutcome.el]),
        h("div", { class: "panel" }, [h("h3", null, "The core tension"),
          h("p", { class: "note", html: "A single verifiable reward at the end must be split across many turns. Give it all to the last turn and you never reinforce the decisive search three steps back. Smear it evenly and you reward the useless turns too.<br><br><b>Outcome-only</b> is unbiased but slow. <b>Process rewards</b> are informative but need a model that is itself gameable. <b>Turn-level GRPO</b> (Flow-GRPO) is the 2026 sweet spot: keep GRPO's critic-free group baseline, but form the group <i>at each turn</i>." })]),
        h("div", { class: "panel" }, [h("h3", null, "Formula"),
          h("div", { class: "formula", html: "return-to-go:  G_t = Σ_{k≥t} γ^{k−t} r_k<br>GRPO (traj):   A = (R − μ_grp)/σ_grp  (all t)<br>turn-GRPO:     A_t = (R_t − μ_grp,t)/σ_grp,t" })]),
      ]),
    ]));
    credit();
    return () => {};
  }

  /* =================================================================
   * MODULE 5 — KL & ENTROPY DYNAMICS
   * ================================================================= */
  function moduleKL(root) {
    root.appendChild(h("div", { class: "module-head" }, [
      h("span", { class: "tag" }, "THE EXPLORATION KNOBS"),
      h("h2", null, "KL & Entropy Dynamics"),
      h("p", { class: "lead" }, "RL for reasoning lives or dies on two dials: the KL leash that keeps the policy near its reference (don't forget what you knew), and entropy (keep exploring). Sweep β and watch the classic tradeoff — too tight a leash and nothing is learned; too loose and the policy collapses."),
    ]));

    const chartSweep = h("canvas", { class: "chart" });
    const chartCurves = h("canvas", { class: "chart-sm" });
    const stBest = statEl("Best β (accuracy)"), stColl = statEl("Collapse risk");
    const btn = h("button", { class: "btn" }, "▶ Run β sweep");
    const betas = [0, 0.1, 0.25, 0.5, 1, 2, 3];
    const info = h("p", { class: "hint" }, "Each bar trains a fresh policy for 220 GRPO updates at that KL β, then reports greedy accuracy. Runs in ~a second.");

    function runSweep() {
      btn.disabled = true; btn.textContent = "training…";
      setTimeout(() => {
        const accs = [], ents = [];
        for (const b of betas) {
          const t = R.newTrainer(555, 24);
          const cfg = { G: 8, prompts: 6, lr: 0.03, beta: b, entropyCoef: 0.004, stepCost: 0.02, advMode: "grpo" };
          let lastEnt = 0;
          for (let i = 0; i < 220; i++) { const m = R.grpoStep(t, cfg); lastEnt = m.entropy; }
          const e = R.evaluate(t.policy, 4242, 200);
          accs.push(e.accuracy); ents.push(lastEnt);
        }
        C.bars(chartSweep, betas.map((b, i) => ({ label: "β=" + b, value: accs[i], color: accs[i] > 0.8 ? "#38e0b0" : accs[i] > 0.4 ? "#ffb547" : "#ff5c7a" })), { showVals: true, max: 1, fmt: (v) => (v * 100).toFixed(0) + "%" });
        C.line(chartCurves, [{ name: "final entropy vs β", color: "#38e0b0", data: betas.map((b, i) => ({ x: b, y: ents[i] })) }], { yMin: 0, xLabel: "KL β" });
        let bi = 0; for (let i = 1; i < accs.length; i++) if (accs[i] > accs[bi]) bi = i;
        stBest.set("β=" + betas[bi], "good");
        const lowBeta = accs[0]; stColl.set(lowBeta < 0.5 ? "high" : "low", lowBeta < 0.5 ? "bad" : "good");
        btn.disabled = false; btn.textContent = "▶ Re-run β sweep";
      }, 30);
    }
    btn.addEventListener("click", runSweep);

    root.appendChild(h("div", { class: "grid cols-32" }, [
      h("div", { class: "grid" }, [
        h("div", { class: "panel" }, [h("h3", null, "Accuracy vs. KL coefficient β"), chartSweep, info]),
        h("div", { class: "panel" }, [h("h3", null, "Final policy entropy vs β"), chartCurves,
          h("p", { class: "hint" }, "A strong KL leash inflates entropy (the policy can't move far from its high-entropy init) — it stays exploratory but never commits to the solution.")]),
      ]),
      h("div", { class: "grid" }, [
        h("div", { class: "panel" }, [h("h3", null, "Readout"), h("div", { class: "stats" }, [stBest.el, stColl.el]),
          h("div", { class: "btnrow", style: "margin-top:10px" }, [btn])]),
        h("div", { class: "panel" }, [h("h3", null, "The two forces"),
          h("div", { class: "formula", html: "J(θ) = E[ A · log π_θ(a|s) ]  − β·KL(π_θ ‖ π_ref)  + c·H(π_θ)" }),
          h("p", { class: "note", html: "<b>β·KL term</b> — pulls the policy toward the frozen reference. Prevents reward-hacking drift and catastrophic forgetting, but too large and no learning happens.<br><br><b>c·H entropy term</b> — pushes probability mass to stay spread out, sustaining exploration so the policy doesn't prematurely lock onto a bad deterministic answer.<br><br>DeepSeek-R1-Zero famously ran with a <i>small</i> KL and let entropy do the exploring; RLHF pipelines lean on a <i>larger</i> KL to stay safe and on-distribution." })]),
        h("div", { class: "panel" }, [h("h3", null, "pass@1 vs pass@k"),
          h("p", { class: "note", html: "Entropy collapse quietly kills <b>pass@k</b>: a razor-sharp policy answers the same way every time, so extra samples add nothing. Keeping some entropy trades a little pass@1 for a lot of pass@k — which is what test-time sampling and majority-vote depend on." })]),
      ]),
    ]));
    runSweep();
    return () => {};
  }

  /* =================================================================
   * MODULE 6 — OBJECTIVE ZOO
   * ================================================================= */
  function moduleZoo(root) {
    root.appendChild(h("div", { class: "module-head" }, [
      h("span", { class: "tag" }, "THE 2026 LANDSCAPE"),
      h("h2", null, "Objective Zoo"),
      h("p", { class: "lead" }, "One task, four critic-free objectives, racing side by side. Below the race: the family tree of RL-for-reasoning algorithms with the actual loss each one optimizes."),
    ]));

    const chart = h("canvas", { class: "chart" });
    const btn = h("button", { class: "btn" }, "▶ Race objectives");
    const modes = [
      { key: "reinforce", name: "REINFORCE", color: "#ff5c7a" },
      { key: "mean", name: "+ mean baseline", color: "#ffb547" },
      { key: "grpo", name: "GRPO", color: "#38e0b0" },
      { key: "rloo", name: "RLOO", color: "#4f8cff" },
    ];
    const info = h("p", { class: "hint" }, "Each line is a fresh policy trained on identical prompts; y = smoothed sampled reward, x = updates. On this deliberately easy task the critic-free methods converge similarly — the differences are at the margins: raw REINFORCE is the noisiest, and GRPO's std-normalization can wobble with small groups. The variance gap widens dramatically on hard, sparse-reward tasks.");
    let raceSeed = 42;
    function race() {
      btn.disabled = true; btn.textContent = "racing…";
      setTimeout(() => {
        const N = 120, rec = 3;
        const curves = modes.map((m) => ({ name: m.name, color: m.color, data: [] }));
        const trainers = modes.map(() => R.newTrainer(raceSeed, 24));
        const ema = modes.map(() => null);
        for (let i = 0; i < N; i++) {
          modes.forEach((m, mi) => {
            const mm = R.grpoStep(trainers[mi], { G: 6, prompts: 5, lr: 0.02, beta: 0, entropyCoef: 0.004, stepCost: 0.02, advMode: m.key });
            ema[mi] = ema[mi] == null ? mm.accuracy : 0.85 * ema[mi] + 0.15 * mm.accuracy;
            if (i % rec === 0) curves[mi].data.push({ x: i, y: ema[mi] });
          });
        }
        C.line(chart, curves, { yMin: 0, yMax: 1, xLabel: "GRPO updates" });
        btn.disabled = false; btn.textContent = "▶ Re-race";
      }, 30);
    }
    btn.addEventListener("click", () => { raceSeed = (raceSeed * 7 + 13) % 100000; race(); });

    const rows = [
      ["REINFORCE", "A = R", "The original policy gradient. Unbiased, brutally high variance.", "1992"],
      ["PPO", "clip(ρ)·A, A from a value net", "Actor-critic with a clipped trust region. The RLHF workhorse — but the critic doubles memory.", "2017"],
      ["DPO", "−log σ(β·Δ log-ratio)", "Skips RL entirely: turns preference pairs into a classification loss. Cheap, offline, no reward model.", "2023"],
      ["RLOO", "A_i = r_i − mean(r_{≠i})", "Leave-one-out baseline. Critic-free, low variance, unbiased.", "2024"],
      ["GRPO", "A = (R−μ)/σ over a group", "DeepSeek's critic-free objective. Group baseline + normalization. The 2026 reference point.", "2024"],
      ["REINFORCE++", "R − batch baseline + KL", "GRPO-era stabilizations (global baseline, token-level KL) on plain REINFORCE.", "2025"],
      ["DAPO / Dr.GRPO", "GRPO − length & std bias fixes", "Decoupled clip, dynamic sampling, and removing GRPO's length/difficulty biases.", "2025"],
      ["Flow-GRPO", "turn-level group advantage", "GRPO for multi-turn agents: group-relative credit at every turn of a tool-use trajectory.", "2026"],
    ];
    const tbl = h("table", { class: "tbl" }, [
      h("tr", null, [h("th", null, "Objective"), h("th", null, "Optimizes (sketch)"), h("th", null, "In one line"), h("th", null, "Year")]),
      ...rows.map((r) => h("tr", null, [h("td", null, h("b", null, r[0])), h("td", { class: "mono" }, r[1]), h("td", null, r[2]), h("td", { class: "mono" }, r[3])])),
    ]);

    root.appendChild(h("div", { class: "grid" }, [
      h("div", { class: "panel" }, [h("h3", null, "Learning-curve race"), chart, info,
        h("div", { class: "btnrow" }, [btn])]),
      h("div", { class: "panel" }, [h("h3", null, "Family tree of RL-for-reasoning objectives"), h("div", { style: "overflow-x:auto" }, tbl),
        h("p", { class: "hint" }, "Sketches are schematic, not exact training losses — see the linked papers for the real formulations.")]),
    ]));
    race();
    return () => {};
  }

  /* =================================================================
   * APP SHELL
   * ================================================================= */
  const MODULES = [
    { id: "trainer", t: "GRPO Trainer", d: "Train a policy live", fn: moduleTrainer },
    { id: "advantage", t: "Advantage Explorer", d: "How groups become signal", fn: moduleAdvantage },
    { id: "hacking", t: "Reward Hacking", d: "When reward ≠ objective", fn: moduleHacking },
    { id: "credit", t: "Credit Assignment", d: "Agentic multi-turn RL", fn: moduleCredit },
    { id: "kldyn", t: "KL & Entropy", d: "The exploration knobs", fn: moduleKL },
    { id: "zoo", t: "Objective Zoo", d: "GRPO · RLOO · DPO · …", fn: moduleZoo },
  ];

  let currentCleanup = null;
  function mount(id) {
    if (currentCleanup) { try { currentCleanup(); } catch (e) {} currentCleanup = null; }
    const main = document.getElementById("main");
    main.innerHTML = "";
    const mod = MODULES.find((m) => m.id === id) || MODULES[0];
    currentCleanup = mod.fn(main) || null;
    document.querySelectorAll(".nav button").forEach((b) => b.classList.toggle("active", b.dataset.id === mod.id));
    try { history.replaceState(null, "", "#" + mod.id); } catch (e) {}
    main.scrollTo ? main.scrollTo(0, 0) : (window.scrollTo(0, 0));
  }

  function build() {
    const app = document.getElementById("app");
    const nav = h("nav", { class: "nav" }, MODULES.map((m, i) =>
      h("button", { "data-id": m.id, onclick: () => mount(m.id) }, [
        h("span", { class: "n" }, String(i + 1)),
        h("span", null, [h("span", { class: "t" }, m.t), h("span", { class: "d" }, m.d)]),
      ])
    ));
    const rail = h("aside", { class: "rail" }, [
      h("div", { class: "brand" }, [h("div", { class: "logo" }), h("div", null, [h("h1", null, "RLVRLab"), h("div", { class: "sub" }, "RL · Verifiable Rewards")])]),
      h("p", { class: "note", style: "margin:10px 0 0;font-size:11px" }, "Everything here runs a real from-scratch RL trainer in your browser. No servers, no libraries, no network."),
      nav,
      h("div", { class: "foot", html: 'Built autonomously with Claude Code.<br>MIT · <a href="https://github.com/middesurya" target="_blank" rel="noopener">github.com/middesurya</a><br><br>Refs: DeepSeek-R1 (Nature 2025), GRPO (DeepSeekMath 2024), RLOO (2024), Flow-GRPO / rStar2-Agent (2026).' }),
    ]);
    const main = h("main", { class: "main", id: "main" });
    app.appendChild(rail); app.appendChild(main);
    const initial = (location.hash || "").replace("#", "");
    mount(MODULES.find((m) => m.id === initial) ? initial : "trainer");
  }

  if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", build);
  else build();
})();
