// node device/join.js <url>: join a LAN host as a headless Chrome GPU client, with nobody at the keyboard
// (e.g. the Mac during a LAN test). Prints the device page's status whenever it changes; exits when the host quits
// (close code 4000) or refuses it. Between runs it stays connected, so it takes part in the next run.
import { chromium } from 'playwright-core';

const url = process.argv[2];
if (!url) {
  console.error('usage: node device/join.js https://<host-ip>:8443/');
  process.exit(2);
}
const browser = await chromium.launch({ channel: 'chrome', headless: true, args: ['--enable-unsafe-webgpu'] });
const page = await (await browser.newContext({ ignoreHTTPSErrors: true })).newPage(); // self-signed host cert
page.on('pageerror', (e) => console.error(`[page error] ${e.message}`));
page.on('console', (m) => { if (m.type() === 'error') console.error(`[console] ${m.text()}`); });
await page.goto(url);

const FIELDS = ['conn', 'run', 'round', 'probe', 'job'];
let last = '';
for (;;) {
  const s = await page.evaluate((ids) => ids.map((id) => `${id}: ${document.getElementById(id)?.textContent}`).join(' | '), FIELDS);
  if (s !== last) console.log(`${new Date().toLocaleTimeString()}  ${(last = s)}`);
  if (/conn: closed|refused/.test(s)) break;
  await page.waitForTimeout(1000);
}
await browser.close();
