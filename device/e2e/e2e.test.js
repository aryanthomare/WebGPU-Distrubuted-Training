// End to end: the real Python host (python -m host.serve) with headless Chrome clients training on the GPU,
// and the dashboard watching. Needs the host's Python environment (torch, aiohttp, cryptography, segno):
// $PYTHON, else ../.venv, else `python`.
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
  throw new Error(`timed out waiting for ${what()}`);
}

const hosts = [];
let browser;
after(async () => {
  for (const h of hosts) h.proc.kill();
  await browser?.close();
});

/** Start python -m host.serve; resolves once it prints its local URL. */
async function startHost(extraArgs = [], config = 'configs/spiral-e2e.toml') {
  const tmp = mkdtempSync(join(tmpdir(), 'wgdt-e2e-'));
  const proc = spawn(python(), ['-m', 'host.serve', config, '--port', '0',
    '--runs', join(tmp, 'runs'), '--cert-dir', join(tmp, 'certs'), ...extraArgs], { cwd: ROOT });
  // extraArgs carries --once for tests that wait for the host to exit after one run
  const h = { proc, tmp, out: '', exitCode: null };
  hosts.push(h);
  proc.stdout.on('data', (d) => { h.out += d; });
  proc.stderr.on('data', (d) => { h.out += d; });
  h.exited = new Promise((res) => proc.on('exit', (code) => { h.exitCode = code; res(code); }));
  await waitFor(() => /^local: /m.test(h.out) || h.exitCode !== null, 60_000, () => 'the host to start');
  assert.equal(h.exitCode, null, `host exited early:\n${h.out}`);
  h.url = h.out.match(/^local: (\S+)/m)[1];
  return h;
}

/** A page in its own context (separate localStorage, so each device page gets its own device ID). */
async function openPage(h, path, label) {
  browser ??= await chromium.launch({ channel: 'chrome', headless: true, args: ['--enable-unsafe-webgpu'] });
  const page = await (await browser.newContext({ ignoreHTTPSErrors: true })).newPage();
  page.on('pageerror', (e) => { h.out += `\n[${label}] ${e.message}`; });
  page.on('console', (m) => { if (m.type() === 'error') h.out += `\n[${label} console] ${m.text()}`; });
  await page.goto(h.url + path);
  return page;
}

async function hostExit(h, ms) {
  let timer;
  const code = await Promise.race([h.exited, new Promise((r) => { timer = setTimeout(() => r('timeout'), ms); })]);
  clearTimeout(timer); // a pending timer would keep this test file open after the test finishes
  return code;
}

function runEvents(h) {
  const runs = join(h.tmp, 'runs');
  const runDir = join(runs, readdirSync(runs)[0]);
  return [runDir, readFileSync(join(runDir, 'events.jsonl'), 'utf8').trim().split('\n').map((l) => JSON.parse(l))];
}

const roundShown = (page) => page.evaluate(() => Number(document.querySelector('#run-round')?.textContent) || 0);

test('two Chrome clients train with the real host while the dashboard watches', { timeout: 240_000 }, async () => {
  const h = await startHost(['--once']);
  const device0 = await openPage(h, '', 'device 0');
  await openPage(h, '', 'device 1');
  await waitFor(() => (h.out.match(/^joined: /mg) ?? []).length >= 2 || h.exitCode !== null, 30_000, () => `two joins:\n${h.out}`);
  // keeping the screen on: headless Chrome may refuse the wake lock, so any real state will do
  const screen = await device0.evaluate(() => document.querySelector('#screen')?.dataset.state ?? null);
  assert.ok(['on', 'needs-tap', 'unsupported', 'released'].includes(screen), `screen state: ${screen}`);
  const dash = await openPage(h, 'dashboard', 'dashboard'); // opened mid-run: rebuilt from the snapshot's history

  let shown = 0; // round 3 has started, so round 1 is evaluated
  for (const end = Date.now() + 60_000; shown < 3 && Date.now() < end;) {
    shown = await roundShown(dash);
    if (shown < 3) await new Promise((r) => setTimeout(r, 250));
  }
  assert.ok(shown >= 3,`dashboard round ${shown}:\n${h.out}`);
  assert.equal(await dash.locator('tr[data-device]').count(), 2);
  assert.equal(await dash.locator('#live g.node').count(), 2); // the live map: one node per device
  const totals = await dash.evaluate(() => ({ ...document.querySelector('#live-totals')?.dataset }));
  assert.ok(Number(totals.runDown) > 0 && Number(totals.runUp) > 0, `live totals: ${JSON.stringify(totals)}`);
  assert.match(await dash.evaluate(() => document.querySelector('#live svg')?.getAttribute('aria-label') ?? ''), /^Host /);
  let points = 0; // round 2 is evaluated while round 3 trains
  for (const end = Date.now() + 10_000; points < 2 && Date.now() < end;) {
    points = await dash.evaluate(() => document.querySelector('#chart-accuracy polyline')?.getAttribute('points')?.trim().split(/\s+/).length ?? 0);
    if (points < 2) await new Promise((r) => setTimeout(r, 100));
  }
  assert.ok(points >= 2, `accuracy chart has ${points} points`);
  assert.equal(await dash.locator('#view canvas').count(), 1);
  const cells = await dash.locator('tr[data-device] td:nth-child(5)').allTextContents(); // the join checks are in
  assert.ok(cells.every((c) => /\d\.\de[+-]\d+/.test(c)), `verification cells: ${JSON.stringify(cells)}`);

  assert.equal(await hostExit(h, 180_000), 0, h.out);
  assert.equal(await dash.evaluate(() => document.querySelector('#run-state')?.textContent), 'done');
  await new Promise((r) => setTimeout(r, 1500)); // every packet is over 0.8 s after it starts (Mac LAN test: dots stuck at done)
  assert.equal(await dash.locator('#live circle.packet, #live .packet-label').count(), 0, 'packets cleared after the run');
  assert.equal(await dash.evaluate(() => document.querySelector('#stop')?.disabled), true);

  const [runDir, ev] = runEvents(h);
  assert.equal(ev.find((e) => e.event === 'run_end').stopped_by, 'max_rounds');
  const results = ev.filter((e) => e.event === 'result');
  assert.equal(results.length, 10);
  assert.equal(new Set(results.map((e) => e.device)).size, 2);
  assert.deepEqual(ev.filter((e) => e.event === 'dropped'), []); // the slow first probe fits the deadline
  const probes = ev.filter((e) => e.event === 'probe'); // each device reports its matmul kernel (probe_result.matmul)
  assert.ok(probes.length && probes.every((e) => ['tiled', 'reg8', 'reg8x4'].includes(e.matmul?.kernel)), JSON.stringify(probes.map((e) => e.matmul)));
  const verifies = ev.filter((e) => e.event === 'verify'); // live verification against M3 on this GPU
  assert.ok(verifies.every((e) => e.ok && e.error < 1e-4), `verify: ${JSON.stringify(verifies.filter((e) => !e.ok))}`);
  assert.deepEqual(verifies.map((e) => `${e.level} ${e.device}`).sort(), // each device once, when it joins
    [...new Set(results.map((e) => `join ${e.device}`))].sort());
  const evals = ev.filter((e) => e.event === 'eval');
  assert.ok(evals.at(-1).loss < evals[0].loss, `loss ${evals[0].loss} -> ${evals.at(-1).loss}`);
  const rep = JSON.parse(execFileSync(python(), ['-m', 'host.experiments.replay', runDir], { cwd: ROOT, encoding: 'utf8' }));
  // each round replayed alone from the GPU's own starting weights, as a check of a whole round measures it: the share of the
  // round's update that differs, ||run - replay|| / ||replay - start|| (round_tolerance 0.05);
  // the whole-run figure compounds float differences over rounds and is logged as research data
  const perRound = Object.values(rep.per_round);
  console.log(`GPU vs M3: per round ${JSON.stringify(rep.per_round)}; whole run (${rep.round} rounds) ${rep.max_rel_err}`);
  assert.equal(perRound.length, 5);
  assert.ok(Math.max(...perRound) <= 0.05, `per-round error ${JSON.stringify(rep.per_round)}`);
});

test('dashboard Stop ends the run gracefully', { timeout: 180_000 }, async () => {
  const h = await startHost(['--once', '--max-rounds', '50']);
  await openPage(h, '', 'device 0');
  await openPage(h, '', 'device 1');
  const dash = await openPage(h, 'dashboard', 'dashboard');
  for (const end = Date.now() + 60_000; (await roundShown(dash)) < 2 && Date.now() < end;) {
    await new Promise((r) => setTimeout(r, 250));
  }
  assert.equal(await dash.evaluate(() => document.querySelector('#stop').textContent.trim()), 'Stop after this round');
  await dash.click('#stop');
  assert.equal(await hostExit(h, 60_000), 0, h.out);
  const [, ev] = runEvents(h);
  assert.equal(ev.find((e) => e.event === 'run_end').stopped_by, 'stop');
  assert.ok(ev.some((e) => e.event === 'stop_requested' && e.source === 'dashboard' && e.force === false));
});

const runState = (page) => page.evaluate(() => document.querySelector('#run-state')?.textContent);

function runFolders(h) {
  const runs = join(h.tmp, 'runs');
  return existsSync(runs) ? readdirSync(runs).sort().map((d) => join(runs, d)) : [];
}

const eventsIn = (dir) => readFileSync(join(dir, 'events.jsonl'), 'utf8').trim().split('\n').map((l) => JSON.parse(l));

test('New run from the dashboard restarts with the same Chrome clients', { timeout: 240_000 }, async () => {
  const h = await startHost(['--max-rounds', '2']); // no --once: the host stays up after the run
  await openPage(h, '', 'device 0');
  await openPage(h, '', 'device 1');
  const dash = await openPage(h, 'dashboard', 'dashboard');
  await waitFor(() => /^done: /m.test(h.out), 90_000, () => `run 1 to end:\n${h.out}`);
  for (const end = Date.now() + 10_000; (await runState(dash)) !== 'done' && Date.now() < end;) {
    await new Promise((r) => setTimeout(r, 100));
  }
  assert.equal(await dash.locator('#continue').isVisible(), true);
  assert.equal(await dash.inputValue('#more-rounds'), '2');
  await dash.click('#new-run'); // the run is done, so no confirmation is asked
  await waitFor(() => (h.out.match(/^done: /mg) ?? []).length >= 2, 90_000, () => `run 2 to end:\n${h.out}`);
  assert.equal(h.exitCode, null, 'the host stays up after run 2');

  const folders = runFolders(h);
  assert.equal(folders.length, 2);
  const devices = folders.map((f) => new Set(eventsIn(f).filter((e) => e.event === 'result').map((e) => e.device)));
  // not an exact count: a sizing overshoot can drop a device for one round (docs/issues.md, M7)
  assert.deepEqual([...devices[1]].sort(), [...devices[0]].sort()); // the same two Chrome clients
  assert.equal(devices[0].size, 2);
  for (const end = Date.now() + 10_000; (await runState(dash)) !== 'done' && Date.now() < end;) {
    await new Promise((r) => setTimeout(r, 100));
  }
  const points = await dash.evaluate(() => document.querySelector('#chart-accuracy polyline')?.getAttribute('points')?.trim().split(/\s+/).length ?? 0);
  assert.equal(points, 2, 'the dashboard shows only run 2');
  assert.equal(await dash.locator('#live g.node').count(), 2, 'the live map rebuilt for run 2');
  h.proc.kill();
  assert.notEqual(await hostExit(h, 10_000), 'timeout');
});

test('two Chrome clients train a GPT with AdamW through the real host (graph version 3)', { timeout: 300_000 }, async () => {
  const h = await startHost(['--once'], 'configs/gpt-e2e.toml');
  await openPage(h, '', 'device 0');
  await openPage(h, '', 'device 1');
  assert.equal(await hostExit(h, 240_000), 0, h.out);
  const [runDir, ev] = runEvents(h);
  assert.equal(ev.find((e) => e.event === 'run_end').stopped_by, 'max_rounds');
  const results = ev.filter((e) => e.event === 'result');
  assert.equal(results.length, 6);
  assert.deepEqual(ev.filter((e) => e.event === 'dropped'), []);
  const verifies = ev.filter((e) => e.event === 'verify');
  console.log(`GPT verify errors: ${JSON.stringify(verifies.map((e) => [e.level, e.steps, e.error]))}`);
  assert.ok(verifies.length === 2 && verifies.every((e) => e.ok), `verify: ${JSON.stringify(verifies.filter((e) => !e.ok))}`);
  const evals = ev.filter((e) => e.event === 'eval');
  assert.ok(evals.at(-1).loss < evals[0].loss, `loss ${evals[0].loss} -> ${evals.at(-1).loss}`);
  const rep = JSON.parse(execFileSync(python(), ['-m', 'host.experiments.replay', runDir], { cwd: ROOT, encoding: 'utf8' }));
  console.log(`GPT, GPU vs M3: per round ${JSON.stringify(rep.per_round)}; whole run ${rep.max_rel_err}`);
  // the share of each round's update that differs (round_tolerance 0.05; AdamW float noise is ~2%)
  assert.ok(Math.max(...Object.values(rep.per_round)) <= 0.05, `per-round error ${JSON.stringify(rep.per_round)}`);
});

test('two Chrome clients train the spiral in async mode', { timeout: 300_000 }, async () => {
  const h = await startHost(['--once'], 'configs/spiral-e2e-async.toml');
  await openPage(h, '', 'device 0');
  await openPage(h, '', 'device 1');
  assert.equal(await hostExit(h, 240_000), 0, h.out);
  const [runDir, ev] = runEvents(h);
  assert.equal(ev.find((e) => e.event === 'run_end').stopped_by, 'max_rounds');
  assert.equal(ev.filter((e) => e.event === 'apply').length, 5);
  assert.deepEqual(ev.filter((e) => e.event === 'upload_rejected'), []);
  const sends = ev.filter((e) => e.event === 'sent');
  const probes = sends.filter((e) => e.what === 'probe');
  console.log(`async network: ${sends.filter((e) => e.what === 'prefetch').length} prefetches, `
    + `${probes.filter((e) => e.cached).length} of ${probes.length} weight downloads skipped by the cache`);
  assert.ok(sends.some((e) => e.what === 'prefetch'), 'no prefetch was sent');
  const verifies = ev.filter((e) => e.event === 'verify');
  console.log(`async verify errors: ${JSON.stringify(verifies.map((e) => [e.level, e.job, e.error]))}`);
  assert.ok(verifies.every((e) => e.ok), `verify: ${JSON.stringify(verifies.filter((e) => !e.ok))}`);
  assert.deepEqual(verifies.map((e) => `${e.level} ${e.device}`).sort(), // each device once, when it joins
    [...new Set(ev.filter((e) => e.event === 'result').map((e) => `join ${e.device}`))].sort());
  const evals = ev.filter((e) => e.event === 'eval');
  assert.ok(evals.at(-1).loss < evals[0].loss, `loss ${evals[0].loss} -> ${evals.at(-1).loss}`);
  const rep = JSON.parse(execFileSync(python(), ['-m', 'host.experiments.replay', runDir], { cwd: ROOT, encoding: 'utf8' }));
  console.log(`async, GPU vs M3: per version ${JSON.stringify(rep.per_round)}; whole run ${rep.max_rel_err}`);
  assert.ok(Object.keys(rep.per_round).length > 0, 'no version could be replayed alone');
  assert.ok(Math.max(...Object.values(rep.per_round)) <= 0.05, `per-version error ${JSON.stringify(rep.per_round)}`);
});

test('two Chrome clients train the spiral with float16 weights down and float16 changes up, gzipped (protocol 5)', { timeout: 300_000 }, async () => {
  const h = await startHost(['--once'], 'configs/spiral-e2e-f16.toml');
  await openPage(h, '', 'device 0');
  await openPage(h, '', 'device 1');
  assert.equal(await hostExit(h, 240_000), 0, h.out);
  const [runDir, ev] = runEvents(h);
  assert.equal(JSON.parse(readFileSync(join(runDir, 'config.json'), 'utf8')).weights, 'float16');
  assert.equal(ev.find((e) => e.event === 'run_end').stopped_by, 'max_rounds');
  const results = ev.filter((e) => e.event === 'result');
  assert.equal(results.length, 10);
  assert.equal(new Set(results.map((e) => e.device)).size, 2);
  // a weights upload where the job asked for a change, or a change that doesn't decode, drops the device
  assert.deepEqual(ev.filter((e) => e.event === 'dropped'), []);
  assert.deepEqual(ev.filter((e) => e.event === 'upload_rejected'), []);
  const uploads = ev.filter((e) => e.event === 'uploaded'); // CompressionStream gzip, inflated by the host
  assert.ok(uploads.length === 10 && uploads.every((e) => e.wire_bytes < e.bytes), JSON.stringify(uploads));
  const verifies = ev.filter((e) => e.event === 'verify'); // M3 from the same float16 start, the change put through float16
  console.log(`float16 verify errors: ${JSON.stringify(verifies.map((e) => [e.level, e.error]))}`);
  assert.ok(verifies.length === 2 && verifies.every((e) => e.ok), `verify: ${JSON.stringify(verifies.filter((e) => !e.ok))}`);
  const evals = ev.filter((e) => e.event === 'eval');
  assert.ok(evals.at(-1).loss < evals[0].loss, `loss ${evals[0].loss} -> ${evals.at(-1).loss}`);
  const rep = JSON.parse(execFileSync(python(), ['-m', 'host.experiments.replay', runDir], { cwd: ROOT, encoding: 'utf8' }));
  console.log(`float16, GPU vs M3: per round ${JSON.stringify(rep.per_round)}; whole run ${rep.max_rel_err}`);
  assert.equal(Object.values(rep.per_round).length, 5);
  assert.ok(Math.max(...Object.values(rep.per_round)) <= 0.05, `per-round error ${JSON.stringify(rep.per_round)}`);
});

test('two Chrome clients stream the spiral (protocol 6): float16 changes of one group a round, merges mid-job', { timeout: 300_000 }, async () => {
  const h = await startHost(['--once'], 'configs/spiral-e2e-stream.toml');
  await openPage(h, '', 'device 0');
  await openPage(h, '', 'device 1');
  const dash = await openPage(h, 'dashboard', 'dashboard');
  assert.equal(await hostExit(h, 240_000), 0, h.out);
  await dash.waitForFunction(() => document.querySelector('#run-state')?.textContent === 'done', null, { timeout: 5000 });
  assert.doesNotMatch(h.out, /\[dashboard\]/); // no event threw
  const seen = await dash.evaluate(() => ({ name: document.querySelector('#run-name').textContent, round: document.querySelector('#run-round').textContent,
    points: ['accuracy', 'round-time', 'chunk'].map((c) => document.querySelector(`#chart-${c} polyline`)?.getAttribute('points').trim().split(/\s+/).length ?? 0),
    status: [...document.querySelectorAll('tr[data-device]')].map((r) => r.dataset.status) }));
  assert.match(seen.name, /streaming, 2 groups$/);
  assert.equal(seen.round, '6');
  assert.ok(seen.points.every((n) => n >= 2), `chart points: ${JSON.stringify(seen)}`);
  assert.deepEqual(seen.status, ['idle', 'idle']);
  const [, ev] = runEvents(h);
  assert.equal(ev.find((e) => e.event === 'run_end').stopped_by, 'max_rounds');
  assert.deepEqual(ev.filter((e) => e.event === 'dropped'), []);
  assert.deepEqual(ev.filter((e) => e.event === 'upload_rejected'), []);
  const results = ev.filter((e) => e.event === 'result');
  assert.ok(results.length > 0 && results.every((e) => e.group === e.round % 2), JSON.stringify(results.map((e) => [e.round, e.group])));
  const devices = [...new Set(results.map((e) => e.device))];
  assert.equal(devices.length, 2);
  const merges = ev.filter((e) => e.event === 'merge');
  console.log(`streaming merges (device, round, step, delay s): ${JSON.stringify(merges.map((e) => [e.device.slice(0, 6), e.round, e.step, e.delay_s]))}`);
  for (const d of devices) assert.ok(merges.some((e) => e.device === d), `no merge applied by ${d}`);
  const full = readFileSync(join(ROOT, 'fixtures/transfer/spiral_change.wgts')).length; // every param's change
  const uploads = ev.filter((e) => e.event === 'uploaded');
  assert.ok(uploads.length > 0 && uploads.every((e) => e.bytes < 0.7 * full), `full ${full}: ${JSON.stringify(uploads.map((e) => e.bytes))}`);
  const verifies = ev.filter((e) => e.event === 'verify');
  assert.ok(verifies.length === 2 && verifies.every((e) => e.ok), `verify: ${JSON.stringify(verifies)}`);
  const evals = ev.filter((e) => e.event === 'eval');
  assert.ok(evals.at(-1).loss < evals[0].loss, `loss ${evals[0].loss} -> ${evals.at(-1).loss}`);
});

test('a Chrome client trains a ResNet: BatchNorm statistics go up, are averaged and match M3', { timeout: 300_000 }, async () => {
  const h = await startHost(['--once'], 'configs/resnet-e2e.toml');
  await openPage(h, '', 'device 0');
  assert.equal(await hostExit(h, 240_000), 0, h.out);
  const [runDir, ev] = runEvents(h);
  assert.equal(ev.find((e) => e.event === 'run_end').stopped_by, 'max_rounds');
  assert.equal(ev.filter((e) => e.event === 'result').length, 2);
  const verifies = ev.filter((e) => e.event === 'verify');
  console.log(`ResNet verify: ${JSON.stringify(verifies.map((e) => [e.level, e.steps, e.error]))}`);
  assert.ok(verifies.length === 1 && verifies[0].ok, `verify: ${JSON.stringify(verifies)}`);
  assert.ok(readFileSync(join(runDir, 'checkpoints', 'round-00002.wgts')).includes('running_var'));
  const evals = ev.filter((e) => e.event === 'eval'); // in evaluation mode: only the averaged running statistics are used
  assert.ok(evals.at(-1).loss < evals[0].loss, `loss ${evals[0].loss} -> ${evals.at(-1).loss}`);
  // no whole-round weights comparison: over 50 steps M3 differs from itself by 0.2-0.5 once its means are rounded
  // like a GPU's (docs/issues.md), so it could not tell a fault from a correct GPU
});
