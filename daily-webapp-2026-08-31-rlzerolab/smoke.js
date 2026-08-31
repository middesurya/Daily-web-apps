const { chromium } = require('playwright');
const path = require('path');

(async () => {
  const exe = path.join(process.env.PLAYWRIGHT_BROWSERS_PATH || '/opt/pw-browsers', 'chromium_headless_shell-1194', 'chrome-linux', 'headless_shell');
  let browser;
  try { browser = await chromium.launch({ executablePath: exe, headless: true, args:['--no-sandbox'] }); }
  catch (e) { browser = await chromium.launch({ headless: true, args:['--no-sandbox'] }); }
  const page = await browser.newPage();
  const errors = [];
  page.on('console', m => { if (m.type() === 'error') errors.push('CONSOLE: ' + m.text()); });
  page.on('pageerror', e => errors.push('PAGEERROR: ' + e.message));

  const url = 'file://' + path.resolve('index.html');
  await page.goto(url, { waitUntil: 'load' });
  await page.waitForTimeout(300);

  function log(s){ console.log(s); }
  let fails = 0;
  const ok = (n,c)=>{ log((c?'PASS ':'FAIL ')+n); if(!c) fails++; };

  // title present
  ok('title contains RLZeroLab', (await page.title()).includes('RLZeroLab'));

  // Module 1: train a bit
  await page.click('#c1-run');
  await page.waitForTimeout(1500);
  await page.click('#c1-run'); // pause
  const c1read = await page.textContent('#c1-readout');
  ok('mod01 readout shows step', /step/.test(c1read) && /pass@1/.test(c1read));
  const rolls = await page.textContent('#c1-rolls');
  ok('mod01 shows sampled rollouts', /reach/.test(rolls));

  // Tab to module 2 and race briefly, then variance
  await page.click('.tab[data-mod="mod02"]');
  await page.waitForTimeout(150);
  await page.click('#c2-run'); await page.waitForTimeout(1200); await page.click('#c2-run');
  ok('mod02 readout populated', /%/.test(await page.textContent('#c2-readout')));
  await page.click('#c2-var');
  await page.waitForFunction(() => document.querySelector('#c2-var').disabled === false, { timeout: 60000 });
  ok('mod02 variance note updated', /control variate/i.test(await page.textContent('#c2-varnote')));

  // Module 3 KL estimators table + train
  await page.click('.tab[data-mod="mod03"]'); await page.waitForTimeout(120);
  ok('mod03 KL estimator table rendered', /k3/.test(await page.textContent('#c3-klest')));
  await page.click('#c3-run'); await page.waitForTimeout(800); await page.click('#c3-run');
  ok('mod03 readout populated', /reward/.test(await page.textContent('#c3-readout')));

  // Module 4 reward hacking
  await page.click('.tab[data-mod="mod04"]'); await page.waitForTimeout(120);
  await page.click('#c4-run'); await page.waitForTimeout(1500); await page.click('#c4-run');
  ok('mod04 readout populated', /TRUE/.test(await page.textContent('#c4-readout')));

  // Module 5 entropy
  await page.click('.tab[data-mod="mod05"]'); await page.waitForTimeout(120);
  await page.click('#c5-run'); await page.waitForTimeout(1000); await page.click('#c5-run');
  ok('mod05 readout populated', /entropy/.test(await page.textContent('#c5-readout')));

  // Module 6 gradient check (runs on load)
  await page.click('.tab[data-mod="mod06"]'); await page.waitForTimeout(200);
  const v6 = await page.textContent('#c6-verdict');
  ok('mod06 gradient verified', /verified/i.test(v6));
  ok('mod06 group table rendered', /advantage/i.test(await page.textContent('#c6-group')));

  // theme toggle
  await page.click('#theme-toggle'); await page.waitForTimeout(100);
  ok('theme toggled', ['light','dark'].includes(await page.getAttribute('html','data-theme')));

  if (errors.length) { log('\n--- JS ERRORS ---'); errors.forEach(e=>log(e)); fails += errors.length; }
  log('\n' + (fails===0 ? 'SMOKE OK' : fails+' SMOKE FAILURE(S)'));
  await browser.close();
  process.exit(fails===0?0:1);
})().catch(e=>{ console.error('HARNESS ERROR', e); process.exit(2); });
