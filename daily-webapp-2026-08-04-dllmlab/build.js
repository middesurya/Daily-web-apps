// Inlines the engine + app-core + worker glue into the single-file index.html.
const fs = require('fs');
const path = require('path');
const dir = __dirname;
const eng = fs.readFileSync(path.join(dir, 'engine.js'), 'utf8');
const app = fs.readFileSync(path.join(dir, 'app-core.js'), 'utf8');
const glue = fs.readFileSync(path.join(dir, 'worker-glue.js'), 'utf8');
// wrap each module in its own IIFE so their top-level declarations (e.g. class
// Model in engine vs. `const {Model}=ENG` in app-core) don't collide in the
// single shared worker scope. Cross-module handoff is via self.ENG / self.APPCORE.
const iife = src => '(function(){\n' + src + '\n})();';
const workerCode = [iife(eng), iife(app), glue].join('\n\n/* ---------------------------------------- */\n\n');
let html = fs.readFileSync(path.join(dir, 'index.template.html'), 'utf8');
html = html.replace('/*__WORKER_CODE__*/', () => workerCode);
if (html.includes('/*__WORKER_CODE__*/')) throw new Error('placeholder not replaced');
fs.writeFileSync(path.join(dir, 'index.html'), html);
new Function(workerCode);   // sanity: must parse cleanly
console.log('built index.html', (html.length / 1024).toFixed(0) + 'KB  (worker', (workerCode.length / 1024).toFixed(0) + 'KB)');
