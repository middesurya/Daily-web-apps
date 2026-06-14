/* Minimal headless DOM to smoke-test app.js for runtime errors. */
const fs = require('fs'), path = require('path');

// ---- controllable timers ----
const rafQ = []; global.requestAnimationFrame = (cb) => { rafQ.push(cb); return rafQ.length; };
global.cancelAnimationFrame = () => {};
const intervals = new Map(); let intId = 1;
global.setInterval = (cb) => { const id = intId++; intervals.set(id, cb); return id; };
global.clearInterval = (id) => intervals.delete(id);
global.setTimeout = (cb) => { return 0; }; global.clearTimeout = () => {};
function pumpRAF(n) { for (let k = 0; k < n; k++) { const q = rafQ.splice(0); for (const cb of q) cb(); } }
function pumpIntervals(n) { for (let k = 0; k < n; k++) for (const cb of [...intervals.values()]) cb(); }

// ---- DOM stubs ----
function makeCtx() {
  const noop = () => {};
  return new Proxy({ measureText: () => ({ width: 10 }), clearRect: noop, beginPath: noop, moveTo: noop, lineTo: noop, stroke: noop, fill: noop, fillRect: noop, arc: noop, fillText: noop, strokeText: noop, setLineDash: noop, save: noop, restore: noop, rect: noop, closePath: noop },
    { get(t, k) { return k in t ? t[k] : undefined; }, set() { return true; } });
}
const VALUES = { 'm1-t': '0.4', 'm3-steps': '4', 'm3-temp': '0.85', 'm4-steps': '4', 'm6-temp': '0.8' };
function makeEl(id, tag) {
  const style = new Proxy({}, { get: (t, k) => k === 'setProperty' ? (() => {}) : t[k], set: (t, k, v) => { t[k] = v; return true; } });
  const classes = new Set();
  const el = {
    id: id || '', tagName: (tag || 'div').toUpperCase(), _tag: tag, style, dataset: {}, width: 440, height: 220,
    value: VALUES[id] !== undefined ? VALUES[id] : '4', textContent: '', title: '', _timer: 0, _children: [],
    classList: { add: c => classes.add(c), remove: c => classes.delete(c), toggle: (c, f) => { f ? classes.add(c) : classes.delete(c); }, contains: c => classes.has(c) },
    set className(v) { classes.clear(); String(v).split(/\s+/).forEach(c => c && classes.add(c)); },
    get className() { return [...classes].join(' '); },
    set innerHTML(v) { el._children = []; }, get innerHTML() { return ''; },
    appendChild(c) { el._children.push(c); return c; },
    setProperty() {}, onclick: null, oninput: null, onchange: null, checked: false,
    getContext: () => makeCtx(),
    querySelectorAll: () => []
  };
  return el;
}
const registry = new Map();
function getById(id) { if (!registry.has(id)) registry.set(id, makeEl(id)); return registry.get(id); }

// elements queried by selector
const tabs = ['intro', 'm1', 'm2', 'm3', 'm4', 'm5', 'm6'].map(t => { const e = makeEl('tab-' + t, 'div'); e.dataset.tab = t; return e; });
const modules = ['intro', 'm1', 'm2', 'm3', 'm4', 'm5', 'm6'].map(t => makeEl('mod-' + t, 'section'));
const m1noise = [makeEl(null, 'input'), makeEl(null, 'input')]; m1noise.forEach((e, i) => e.value = i ? 'uniform' : 'absorbing');
const m1sched = [makeEl(null, 'input'), makeEl(null, 'input')]; m1sched.forEach((e, i) => e.value = i ? 'cosine' : 'linear');

global.document = {
  readyState: 'complete',
  getElementById: getById,
  createElement: (tag) => makeEl(null, tag),
  addEventListener: () => {},
  querySelectorAll: (sel) => {
    if (sel === '.tab') return tabs;
    if (sel === '.module') return modules;
    if (sel === '.needs-model') return [];
    if (sel.includes('m1noise')) return m1noise;
    if (sel.includes('m1sched')) return m1sched;
    return [];
  }
};
global.window = global;

// ---- load engine, lang, app in this global ----
function load(f) { const code = fs.readFileSync(path.join(__dirname, f), 'utf8'); (0, eval)(code); }
let failed = false;
function step(name, fn) { try { fn(); console.log('  ok  ', name); } catch (e) { failed = true; console.log('  FAIL', name, '::', e.message, '\n', (e.stack || '').split('\n').slice(1, 4).join('\n')); } }

step('load engine', () => load('engine.js'));
step('load lang', () => load('lang.js'));
step('load app (init)', () => load('app.js'));

// drive interactions
step('switch to m1 + drag t', () => { getById('m1-t').value = '0.6'; getById('m1-t').oninput(); m1noise[1].onchange(); m1sched[1].onchange(); });
step('train denoiser (~150 steps)', () => { getById('m2-train').onclick(); pumpRAF(26); });
step('new probe', () => getById('m2-newprobe').onclick());
step('generate (M3) + animate', () => { getById('m3-gen').onclick(); pumpIntervals(12); });
step('M3 at T=1', () => { getById('m3-steps').value = '1'; getById('m3-gen').onclick(); pumpIntervals(12); });
step('confidence vs random (M4)', () => getById('m4-run').onclick());
step('train AR baseline', () => { getById('m5-traina').onclick(); pumpRAF(26); });
step('arena benchmark', () => getById('m5-arena').onclick());
step('animate race', () => { getById('m5-race').onclick(); pumpIntervals(10); });
step('M6 fix robot + infill', () => { getById('m6-robot').onclick(); getById('m6-infill').onclick(); });
step('M6 clear + infill', () => { getById('m6-clear').onclick(); getById('m6-infill').onclick(); });

// report key state
try {
  console.log('\nstate after run:');
  console.log('  m2-step textContent:', getById('m2-step').textContent);
  console.log('  m2-loss textContent:', getById('m2-loss').textContent);
  console.log('  m3-verdict:', getById('m3-verdict').textContent);
  console.log('  m4-conf:', getById('m4-conf').textContent, ' m4-rand:', getById('m4-rand').textContent);
  console.log('  m5-arstep:', getById('m5-arstep').textContent);
  console.log('  m6-verdict:', getById('m6-verdict').textContent);
} catch (e) { console.log('state read error', e.message); }
console.log(failed ? '\nSMOKE TEST: FAILURES PRESENT' : '\nSMOKE TEST: ALL OK');
process.exit(failed ? 1 : 0);
