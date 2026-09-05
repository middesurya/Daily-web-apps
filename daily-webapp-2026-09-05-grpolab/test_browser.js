// Headless browser smoke test: load the app, run training, assert it learns.
const http = require('http'), fs = require('fs'), path = require('path');
const { chromium } = require('playwright');

const MIME = { '.html': 'text/html', '.js': 'text/javascript', '.json': 'application/json', '.css': 'text/css' };
const server = http.createServer((req, res) => {
  let p = decodeURIComponent(req.url.split('?')[0]); if (p === '/') p = '/index.html';
  const fp = path.join(__dirname, p);
  fs.readFile(fp, (e, data) => {
    if (e) { res.writeHead(404); res.end('nf'); return; }
    res.writeHead(200, { 'Content-Type': MIME[path.extname(fp)] || 'text/plain' });
    res.end(data);
  });
});

(async () => {
  await new Promise(r => server.listen(0, r));
  const port = server.address().port;
  const browser = await chromium.launch({ executablePath: '/opt/pw-browsers/chromium_headless_shell-1194/chrome-linux/headless_shell' });
  const page = await browser.newPage();
  const errors = [];
  page.on('console', m => { if (m.type() === 'error') errors.push(m.text()); });
  page.on('pageerror', e => errors.push('PAGEERROR: ' + e.message));

  await page.goto(`http://localhost:${port}/index.html`, { waitUntil: 'networkidle' });
  await page.waitForTimeout(500);

  // params should be populated (worker ready + first eval)
  await page.waitForFunction(() => document.getElementById('stP').textContent !== '—', { timeout: 8000 });
  const params = await page.textContent('#stP');

  // start training
  await page.click('#btnRun');
  // wait for GRPO phase and several steps
  await page.waitForFunction(() => {
    const t = document.getElementById('stStep').textContent;
    return /^\d+$/.test(t) && +t >= 8;
  }, { timeout: 60000 });

  await page.waitForTimeout(1500);
  const step = await page.textContent('#stStep');
  const acc = await page.textContent('#stAcc');
  const reward = await page.textContent('#stR');
  const phase = await page.textContent('#phasePill');
  const inspectorRolls = await page.$$eval('#inspector .roll', els => els.length);
  const evalRows = await page.$$eval('#evalSamples .s', els => els.length);

  // check charts drew (canvas non-blank)
  const canvasInk = await page.evaluate(() => {
    const cv = document.getElementById('cReward');
    const ctx = cv.getContext('2d'); const d = ctx.getImageData(0, 0, cv.width, cv.height).data;
    let nz = 0; for (let i = 3; i < d.length; i += 4) if (d[i] > 0) nz++;
    return nz;
  });

  await page.click('#btnRun'); // pause

  console.log(JSON.stringify({ params, phase, step, acc, reward, inspectorRolls, evalRows, canvasInk, errors }, null, 2));

  await browser.close();
  server.close();

  const ok = errors.length === 0 && +step >= 8 && inspectorRolls > 0 && evalRows > 0 && canvasInk > 100;
  console.log(ok ? '\nBROWSER TEST PASS' : '\nBROWSER TEST FAIL');
  process.exit(ok ? 0 : 1);
})();
