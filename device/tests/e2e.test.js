// End to end: the real Python host (python -m host.serve) with two headless Chrome clients training on the GPU.
// Needs the host's Python environment (torch, aiohttp, cryptography): $PYTHON, else ../.venv, else `python`.
import assert from 'node:assert/strict';
import { execFileSync, spawn } from 'node:child_process';
import { existsSync, mkdtempSync, readdirSync, readFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { after, test } from 'node:test';
import { fileURLToPath } from 'node:url';

import { chromium } from 'playwright-core';

const ROOT = fileURLToPath(new URL('../../', import.meta.url));

function python() {
  if (process.env.PYTHON) return process.env.PYTHON;
  for (const p of ['.venv/bin/python', '.venv/Scripts/python.exe']) if (existsSync(join(ROOT, p))) return join(ROOT, p);
  return 'python';
}

async function waitFor(cond, ms, what) {
  for (const end = Date.now() + ms; Date.now() < end;) {
    if (cond()) return;
    await new Promise((r) => setTimeout(r, 100));
  }
  throw new Error(`timed out waiting for ${what}`);
}

let host, browser;
after(async () => {
  host?.kill();
  await browser?.close();
});

test('two Chrome clients train with the real host', { timeout: 240_000 }, async () => {
  const tmp = mkdtempSync(join(tmpdir(), 'wgdt-e2e-'));
  host = spawn(python(), ['-m', 'host.serve', 'configs/spiral-e2e.toml', '--port', '0',
    '--runs', join(tmp, 'runs'), '--cert-dir', join(tmp, 'certs')], { cwd: ROOT });
  let out = '';
  host.stdout.on('data', (d) => { out += d; });
  host.stderr.on('data', (d) => { out += d; });
  let exitCode = null;
  const exited = new Promise((res) => host.on('exit', (code) => { exitCode = code; res(code); }));
  await waitFor(() => /^local: /m.test(out) || exitCode !== null, 60_000, 'the host to start');
  assert.equal(exitCode, null, `host exited early:\n${out}`);
  const url = out.match(/^local: (\S+)/m)[1];

  browser = await chromium.launch({ channel: 'chrome', headless: true, args: ['--enable-unsafe-webgpu'] });
  for (let i = 0; i < 2; i++) { // separate contexts: separate localStorage, so two device IDs
    const page = await (await browser.newContext({ ignoreHTTPSErrors: true })).newPage();
    page.on('pageerror', (e) => { out += `\n[page ${i}] ${e.message}`; });
    page.on('console', (m) => { if (m.type() === 'error') out += `\n[page ${i} console] ${m.text()}`; });
    await page.goto(url);
  }
  await waitFor(() => (out.match(/^joined: /mg) ?? []).length >= 2 || exitCode !== null, 30_000, `two joins:\n${out}`);
  let timer;
  const code = await Promise.race([exited, new Promise((r) => { timer = setTimeout(() => r('timeout'), 180_000); })]);
  clearTimeout(timer); // a pending timer would keep this test file open after the test finishes
  assert.equal(code, 0, out);

  const runs = join(tmp, 'runs');
  const runDir = join(runs, readdirSync(runs)[0]);
  const ev = readFileSync(join(runDir, 'events.jsonl'), 'utf8').trim().split('\n').map((l) => JSON.parse(l));
  assert.equal(ev.find((e) => e.event === 'run_end').stopped_by, 'max_rounds');
  const results = ev.filter((e) => e.event === 'result');
  assert.equal(results.length, 10);
  assert.equal(new Set(results.map((e) => e.device)).size, 2);
  assert.deepEqual(ev.filter((e) => e.event === 'dropped'), []); // Review Focus 2: slow first probe fits the deadline
  const evals = ev.filter((e) => e.event === 'eval');
  assert.ok(evals.at(-1).loss < evals[0].loss, `loss ${evals[0].loss} -> ${evals.at(-1).loss}`);
  const rep = JSON.parse(execFileSync(python(), ['-m', 'host.experiments.replay', runDir], { cwd: ROOT, encoding: 'utf8' }));
  // each round replayed alone from the GPU's own starting weights (the live-verification measure, tolerance 1e-4);
  // the whole-run figure compounds float differences over rounds and is logged as research data
  const perRound = Object.values(rep.per_round);
  console.log(`GPU vs M3: per round ${JSON.stringify(rep.per_round)}; whole run (${rep.round} rounds) ${rep.max_rel_err}`);
  assert.equal(perRound.length, 5);
  assert.ok(Math.max(...perRound) <= 1e-4, `per-round error ${JSON.stringify(rep.per_round)}`);
});
