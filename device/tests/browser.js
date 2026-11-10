// Node side of the GPU test harness: one headless Chrome page that serves repo files at https://wgdt.test/.
// GPU tests run inside that page (real browser WebGPU), because the `webgpu` npm package crashes on this machine.
import { readFile } from 'node:fs/promises';
import { extname } from 'node:path';

import { chromium } from 'playwright-core';

const ROOT = new URL('../../', import.meta.url);
const TYPES = { '.js': 'text/javascript', '.json': 'application/json', '.html': 'text/html', '.wgts': 'application/octet-stream' };

let session;
const pageErrors = [];

/** An uncaught error in the page fails the next harness call instead of only being logged. */
function throwPageErrors() {
  if (pageErrors.length) throw new Error(`uncaught error(s) in the test page: ${pageErrors.splice(0).join('; ')}`);
}

function open() {
  session ??= (async () => {
    // installed Chrome (no browser download); WebGPU needs a secure origin, hence the routed https host
    const browser = await chromium.launch({ channel: 'chrome', headless: !process.env.WGDT_HEADED, args: ['--enable-unsafe-webgpu'] });
    const page = await browser.newPage();
    page.on('pageerror', (e) => pageErrors.push(e.message));
    await page.route('https://wgdt.test/**', async (route) => {
      const path = decodeURIComponent(new URL(route.request().url()).pathname).slice(1);
      try {
        await route.fulfill({ body: await readFile(new URL(path, ROOT)), contentType: TYPES[extname(path)] ?? 'application/octet-stream' });
      } catch {
        await route.fulfill({ status: 404, body: `not found: ${path}` });
      }
    });
    await page.goto('https://wgdt.test/device/tests/page.html');
    return { browser, page };
  })();
  return session;
}

/** Call an exported function of device/tests/cases.js inside the page. */
export async function inPage(fnName, ...args) {
  return evaluate(async ({ fnName, args }) => (await import('/device/tests/cases.js'))[fnName](...args), { fnName, args });
}

/** Evaluate an arbitrary async function in the page (for one-off checks). */
export async function evaluate(fn, arg) {
  const { page } = await open();
  throwPageErrors();
  const result = await page.evaluate(fn, arg);
  throwPageErrors();
  return result;
}

export async function closeBrowser() {
  if (session) await (await session).browser.close();
  session = undefined;
}
