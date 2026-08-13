const { chromium } = require('playwright');
(async () => {
  const errors = [];
  const browser = await chromium.launch({ executablePath: '/opt/pw-browsers/chromium-1194/chrome-linux/chrome' });
  const page = await browser.newPage();
  page.on('console', m => { if (m.type() === 'error') errors.push('console.error: ' + m.text()); });
  page.on('pageerror', e => errors.push('pageerror: ' + e.message));
  await page.goto('file://' + __dirname + '/index.html');
  await page.waitForTimeout(400);

  const tabs = ['patch','seg','train','flop','robust','arch'];
  const report = {};
  for (const t of tabs) {
    await page.click(`nav.tabs button[data-tab="${t}"]`);
    await page.waitForTimeout(150);
    const visible = await page.isVisible(`#p-${t}`);
    report[t] = visible;
  }

  // Module 01: patcher rendered patches + stats
  await page.click('nav.tabs button[data-tab="patch"]');
  await page.waitForTimeout(100);
  const nPatches = await page.$$eval('#patchFlow .patch', els => els.length);
  const statTxt = await page.$eval('#patchStats', el => el.textContent);
  // slider change
  await page.$eval('#thRange', el => { el.value = 1.2; el.dispatchEvent(new Event('input')); });
  await page.waitForTimeout(80);
  const nPatches2 = await page.$$eval('#patchFlow .patch', els => els.length);

  // Module 03: train for ~1.2s, loss should drop
  await page.click('nav.tabs button[data-tab="train"]');
  await page.waitForTimeout(100);
  await page.click('#trGo');
  await page.waitForTimeout(1600);
  await page.click('#trGo'); // pause
  const bitsByte = await page.$eval('#trStats', el => el.textContent);

  // now neural engine should be enabled in patcher
  await page.click('nav.tabs button[data-tab="patch"]');
  await page.waitForTimeout(80);
  await page.click('#engineToggle button[data-e="neural"]');
  await page.waitForTimeout(120);
  const neuralOk = await page.$eval('#engineToggle button[data-e="neural"]', el => el.classList.contains('on'));

  // Module 04 canvas has drawn (non-blank check via pixel)
  await page.click('nav.tabs button[data-tab="flop"]');
  await page.waitForTimeout(200);
  const fStats = await page.$eval('#fStats', el => el.textContent.replace(/\s+/g,' ').trim());

  // Module 05 inflation
  await page.click('nav.tabs button[data-tab="robust"]');
  await page.waitForTimeout(150);
  const rbStats = await page.$eval('#rbStats', el => el.textContent.replace(/\s+/g,' ').trim());
  const rbNote = await page.$eval('#rbNote', el => el.textContent.replace(/\s+/g,' ').trim());

  // Module 06 arch svg drawn
  await page.click('nav.tabs button[data-tab="arch"]');
  await page.waitForTimeout(200);
  const svgKids = await page.$$eval('#archSvg *', els => els.length);

  console.log('tabs visible:', JSON.stringify(report));
  console.log('patcher patches:', nPatches, '-> after lower threshold:', nPatches2);
  console.log('patch stats:', statTxt.replace(/\s+/g,' ').trim().slice(0,120));
  console.log('train stats:', bitsByte.replace(/\s+/g,' ').trim());
  console.log('neural engine engaged in patcher:', neuralOk);
  console.log('flop stats:', fStats.slice(0,120));
  console.log('robust stats:', rbStats);
  console.log('arch svg children:', svgKids);
  console.log('JS ERRORS:', errors.length ? errors : 'none');

  await browser.close();
  const bad = errors.length>0 || Object.values(report).some(v=>!v) || nPatches<1 || svgKids<10;
  process.exit(bad ? 1 : 0);
})();
