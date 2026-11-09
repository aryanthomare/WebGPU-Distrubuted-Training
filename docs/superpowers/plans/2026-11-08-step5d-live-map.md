# Build step 5d: live map Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** A full-width "Live" panel on the dashboard: the host and every device as a network map, with packets moving
along the spokes as the round happens, device phase rings, health dots, and bytes moved.

**Architecture:** The host logs one new event, `sent`, when `NetDevice` sends a `probe` or `job` message. The
dashboard's pure reducer (`dashboard/state.js`) gains host phase, per-device phase timing and byte totals. A new
`dashboard/live.js` holds pure helpers (layout, health, ring, packet, labels; Node-tested) and `createLiveView(svg)`,
which draws the map in inline SVG and animates packets with `requestAnimationFrame`. `app.js` renders it and pulses
it with live events only.

**Tech Stack:** Python 3.14 + aiohttp (host), plain ES modules + inline SVG (dashboard), `node --test`, Playwright e2e.

**Spec:** `docs/assumptions.md` → "Live map (user confirmed 2026-11-08, build step 5d)"; `spec/protocol.md` →
"Dashboard" (the `sent` event).

## Global Constraints

- `sent` event: `{"event": "sent", "round", "device", "what": "probe"|"job", "bytes", "parts"}`; `parts` for a probe:
  `weights`, `batch`, plus `graph` on the first probe sent over a connection (a `NetDevice`); for a job: `chunk`.
  `bytes` = sum of `parts`. Logged when the message is sent, before `send_json`.
- Dashboard works offline: no CDN, system fonts, colours from the page's CSS tokens (light and dark).
- Phase ring: dashed teal probing; purple arc training (progress = elapsed / (steps × last round's seconds per step),
  spinning when unknown); orange once uploaded this round.
- Health dot: grey disconnected; red dropped this round or latest check failed; amber last round > 1.5 × target
  seconds; else green (checked in that order).
- Packets run along the spoke in about 0.8 s. Down (teal): probe, chunk. Up (orange): weights; small dot for a probe
  result. Only live events animate, never the snapshot's history.
- Reduced motion (`prefers-reduced-motion: reduce`): no moving dots; the spoke highlights for 0.8 s and the label shows.
- The map has an `aria-label` summary; the devices table stays the text equivalent.

## Review Focus

1. A device that joins mid-round: it appears on the map, idle, is not counted in the host's "n of m", and gets no
   packets until the next round. (Task 2 test.)
2. A new run's snapshot while packets are in flight: the map rebuilds to the new device set; `pulse` for a device not
   on the map does nothing. (Task 4 e2e restart test checks node count after run 2.)
3. Host and dashboard clocks differ: training progress uses the host-clock estimate (`lastT` + time since it arrived),
   never `Date.now()` against host `t`. (Task 3 `ring` test with an explicit `now`.)
4. Every device in a round dropped during the probe: no jobs follow, the run pauses; the host label shows the run
   state ("waiting for devices"), not a stuck "probing 0 of 2". (Task 3 `hostLabel` test.)
5. Many devices (12): layout points stay distinct and on the ellipse. (Task 3 `layout` test.)

---

### Task 1: host logs `sent`

**Files:**
- Modify: `host/coordinator/netdevice.py` (`__init__`, `probe`, `train`)
- Test: `tests/host/test_live.py` (new)

**Interfaces:**
- Produces: `sent` events in `events.jsonl` and on the dashboard stream (via `self.log.event`).

- [ ] **Step 1: Write the failing test** `test_sent_logged_for_every_probe_and_job` in `tests/host/test_live.py`:
  run `NET` (from `test_net`, 3 rounds) with two `NetClient`s using `test_net.start`, then from `events(s)`:

```python
sent = [e for e in ev if e["event"] == "sent"]
for d in ("dev-a", "dev-b"):
    mine = [e for e in sent if e["device"] == d]
    assert [(e["round"], e["what"]) for e in mine] == [(1, "probe"), (1, "job"), (2, "probe"), (2, "job"), (3, "probe"), (3, "job")]
    assert all(e["bytes"] == sum(e["parts"].values()) and e["bytes"] > 0 for e in mine)
    probes = [e for e in mine if e["what"] == "probe"]
    assert "graph" in probes[0]["parts"] and all("graph" not in p["parts"] for p in probes[1:])
    assert all(set(p["parts"]) - {"graph"} == {"weights", "batch"} for p in probes)
    assert all(set(e["parts"]) == {"chunk"} for e in mine if e["what"] == "job")
    up = {e["round"]: e["bytes"] for e in ev if e["event"] == "uploaded" and e["device"] == d}
    assert all(p["parts"]["weights"] == up[p["round"]] for p in probes)   # same tensors, same encoding
idx = {id(e): i for i, e in enumerate(ev)}
for d in ("dev-a", "dev-b"):   # sent goes out before the device's reply is logged
    s1 = next(e for e in sent if e["device"] == d and e["round"] == 1 and e["what"] == "probe")
    p1 = next(e for e in ev if e["event"] == "probe" and e["device"] == d)
    assert idx[id(s1)] < idx[id(p1)]
```

- [ ] **Step 2: Run it** — `python -m pytest -q -p no:logging tests/host/test_live.py`. Expected: FAIL (no `sent` events).
- [ ] **Step 3: Implement** in `NetDevice`: `self._graph_sent = False` in `__init__`; in `probe`, keep the encoded
  bytes, build `parts = {"weights": len(w), "batch": len(b)}`, add `"graph": len(self.store.get(self.graph_id))` and
  set `_graph_sent` when it is false, then `self.log.event("sent", round=rnd, device=self.device_id, what="probe",
  bytes=sum(parts.values()), parts=parts)` before `_exchange`. Same in `train` with `parts = {"chunk": len(c)}`.
  `_graph_sent` is per connection and survives `Server.attach` (the device keeps its compiled graph across runs).
- [ ] **Step 4: Run it** — same command. Expected: PASS. Then `python -m pytest -q -p no:logging` → all pass.
- [ ] **Step 5: Commit** — `git add host/coordinator/netdevice.py tests/host/test_live.py && git commit -m "feat(host): sent event when a probe or job goes out (sizes of what the device will download)"`

### Task 2: reducer tracks host phase, device phase timing and bytes

**Files:**
- Modify: `dashboard/state.js`
- Test: `device/tests/dashboard.test.js` (append)

**Interfaces:**
- Produces on the state (all from events, so a reload rebuilds them from history):
  - `state.host = { phase: 'idle'|'probing'|'training'|'averaging', of: number, waiting: Set<string> }` — devices
    still outstanding in the current phase; "back" = `of - waiting.size`.
    - `round_start`: `phase 'probing'`, `waiting` = the round's devices, `of` = their count.
    - `probe`: delete the device from `waiting`. `dropped`: delete it from `waiting` (any phase).
    - first `job` of a round: `phase 'training'`, `waiting` = empty, `of` 0; each `job` adds its device, `of += 1`.
    - after a `result` or `dropped` in `training` that empties `waiting`: `phase 'averaging'`. `eval`: `phase 'idle'`.
  - per device: `phaseT` (event `t` of its last status change: `round_start`, `job`, `uploaded`, `result`, `dropped`),
    `secPerStep` (on `result`: `e.seconds / d.steps`, else unchanged; starts `null`), `uploadedRound` (round of its last
    `uploaded`, starts `null`).
  - `state.bytes = { roundDown, roundUp, runDown, runUp }`, all 0 at start; `round_start` zeroes the round pair;
    `sent` adds `e.bytes` to both down totals; `uploaded` adds `e.bytes` to both up totals.

- [ ] **Step 1: Write the failing tests** (append; reuse `ev`, `RUN`, `oneRound`):
  - `host phase follows the round`: after `round_start` (devices a, b) → `probing`, of 2, back 0; after one `probe`
    → back 1; after both `job`s → `training`, of 2, back 0; after one `result` → back 1; after the second →
    `averaging`; after `eval` → `idle`.
  - `a drop counts as back and can end the phase`: round_start a,b; probe a; probe b; job a; job b; result a;
    `dropped` b (phase `train`) → `averaging`, and device b `status === 'dropped'`.
  - `a device joining mid-round is not counted`: round_start a,b, then `joined` c → `of` 2, `waiting` has no c,
    `state.devices.get('c').status === 'idle'`.
  - `bytes totals`: `sent` 100 + `sent` 50 + `uploaded` 30 → `{roundDown:150, roundUp:30, runDown:150, runUp:30}`;
    next `round_start` → round pair 0, run pair kept.
  - `device phase timing`: `job` (steps 10, t=T) sets `phaseT` T; `result` with `seconds` 2 → `secPerStep` 0.2;
    `uploaded` round 1 → `uploadedRound` 1.
- [ ] **Step 2: Run** — `npm test -- tests/dashboard.test.js` in `device/`. Expected: the new tests FAIL.
- [ ] **Step 3: Implement** the fields above in `initialState`/`device()`/`applyEvent`. `sent` is not a feed kind.
- [ ] **Step 4: Run** — same. Expected: all dashboard tests PASS.
- [ ] **Step 5: Commit** — `git commit -am "feat(dashboard): reducer tracks host phase, device phase timing and bytes moved"`

### Task 3: pure live-map helpers

**Files:**
- Create: `dashboard/live.js` (pure exports here; Task 4 adds `createLiveView` to the same file. No DOM use at
  module scope, so Node can import it.)
- Test: `device/tests/live.test.js` (new)

**Interfaces:**
- Consumes: Task 2's state fields.
- Produces:
  - `layout(n, w, h) → [{x, y}]`: points on the ellipse centred `(w/2, h/2)`, `rx = 0.36 w`, `ry = 0.34 h`,
    angle `-π/2 + 2πi/n` (first device straight above the host). `n = 0` → `[]`.
  - `health(d, targetSeconds) → 'grey'|'red'|'amber'|'green'` (Global Constraints order; red when
    `d.status === 'dropped'` or `d.verify?.ok === false`; amber when `d.roundS > 1.5 * targetSeconds`).
  - `ring(d, round, now) → { kind: 'probing'|'training'|'uploaded'|'none', progress: number|null }`. `probing` / `training` from
    `d.status`; `uploaded` when `d.uploadedRound === round` and status is `uploading` or `idle`; else `none`; `training` progress =
    `clamp((now - d.phaseT) / (d.steps * d.secPerStep), 0, 1)`, `null` when `secPerStep` is `null`.
  - `fmtBytes(n) → string`: base 1000; `< 1000` → `"512 B"`, `< 1e6` → `"9.6 KB"`, else `"4.2 MB"` (one decimal).
  - `packetFor(e) → { device, dir: 'down'|'up', label, small } | null`: `sent` → down,
    `` `↓ ${e.what === 'job' ? 'chunk' : 'probe'} · ${fmtBytes(e.bytes)}` ``; `uploaded` → up,
    `` `↑ weights · ${fmtBytes(e.bytes)}` ``; `probe` → up, `'↑ probe result'`, `small: true`; anything else → `null`.
  - `hostLabel(state) → string`: run state `waiting` or `paused` → `'waiting for devices'`; `stopping` → `'stopping'`;
    `done` → `'done'`; otherwise by `state.host.phase`: `` `probing · ${back} of ${of} back` ``,
    `` `training · ${back} of ${of} back` ``, `'averaging and evaluating'`, `'between rounds'`.
  - `summary(state) → string` for the `aria-label`: `` `Host ${hostLabel}. ${n} devices: ${name} ${status}, …` ``.

- [ ] **Step 1: Write the failing tests** in `device/tests/live.test.js`:
  - `layout`: `layout(4, 900, 380)` ≈ top, right, bottom, left of centre (450,190) with rx 324, ry 129.2 (within 1e-9);
    `layout(12, 900, 380)` gives 12 distinct points, each with `((x-450)/324)² + ((y-190)/129.2)² ≈ 1`; `layout(0, …)` is `[]`.
  - `health`: a disconnected device that also failed a check → `grey`; dropped → `red`; `verify.ok false` → `red`;
    `roundS 3.1`, target 2 → `amber`; `roundS 2.9` → `green`; a new device (all `null`) → `green`.
  - `ring`: training with `phaseT 100`, steps 10, secPerStep 0.2, `now 101` → progress 0.5; `now 99` → 0; `now 200`
    → 1; `secPerStep null` → progress `null`; uploaded this round → `uploaded`; uploaded last round and idle → `none`.
  - `fmtBytes`: 512 → `"512 B"`, 9620 → `"9.6 KB"`, 4_200_000 → `"4.2 MB"`.
  - `packetFor`: `sent` job 61000 → `{dir:'down', label:'↓ chunk · 61.0 KB', small:false}`; `uploaded` 3100 →
    `'↑ weights · 3.1 KB'`; `probe` → small up; `eval` → `null`.
  - `hostLabel`: running + probing (of 2, waiting 1) → `'probing · 1 of 2 back'`; run state `paused` while host phase
    is still `probing` with `of 2`, `waiting` empty → `'waiting for devices'`; `done` → `'done'`.
- [ ] **Step 2: Run** — `npm test -- tests/live.test.js` in `device/`. Expected: FAIL (module not found).
- [ ] **Step 3: Implement** the exports in `dashboard/live.js`.
- [ ] **Step 4: Run** — same, then `npm test -- tests/dashboard.test.js tests/live.test.js`. Expected: PASS.
- [ ] **Step 5: Commit** — `git add dashboard/live.js device/tests/live.test.js && git commit -m "feat(dashboard): live map helpers (layout, health, ring, packets, labels)"`

### Task 4: the Live panel on the page, docs

**Files:**
- Modify: `dashboard/live.js` (add `createLiveView`), `dashboard/index.html` (panel + styles), `dashboard/app.js`
- Modify: `device/tests/e2e.test.js`
- Modify: `docs/plans.md` (status checklist), `CLAUDE.md` (phase line)

**Interfaces:**
- Consumes: Task 3's helpers, Task 2's state.
- Produces: `createLiveView(svg, { now, reducedMotion }) → { render(state), pulse(event) }`. `now()` returns the
  host-clock estimate (seconds). DOM it writes, inside the `svg` (viewBox `0 0 900 380`): `g#live-host` (box +
  `hostLabel`), `text#live-totals` with `data-run-down` / `data-run-up` (byte counts) and the text
  `` `round ${r}  ↓ ${fmtBytes(roundDown)}  ↑ ${fmtBytes(roundUp)}     run  ↓ … ↑ …` ``, one `line.spoke[data-device]`
  (`data-dropped="true"` while that device's status is `dropped`) and one `g.node[data-device]` per device (circle,
  ring, health dot with `data-health`, name/phase and "last round … GPU … · other …" and check text), `circle.packet`
  for packets in flight. Sets the svg's `aria-label` to `summary(state)`.

- [ ] **Step 1: Write the failing e2e assertions** in `device/tests/e2e.test.js`:
  - In `two Chrome clients train with the real host while the dashboard watches`, after the existing devices-table
    assertion: `#live g.node` count is 2; `#live-totals` `data-run-down` > 0 and `data-run-up` > 0; the svg's
    `aria-label` contains `Host`.
  - In `New run from the dashboard restarts with the same Chrome clients`, after run 2 is shown done: `#live g.node`
    count is 2.
- [ ] **Step 2: Run** — `npm test -- tests/e2e.test.js` in `device/`. Expected: FAIL (`#live` not found).
- [ ] **Step 3: Implement.**
  - `index.html`: `<section id="live"><h2>Live</h2><svg viewBox="0 0 900 380" role="img" aria-label="Live map"></svg></section>`
    between `</header>` and `.cols`, `margin-bottom: 16px`; tokens `--down: var(--series-1)`, `--up: var(--series-2)`,
    `--gpu: var(--series-3)` used by the map's CSS (works in both themes); svg `width: 100%; height: auto`.
  - `createLiveView`: rebuild nodes and spokes when the set of device IDs changes (a new run's snapshot), otherwise
    update them in place. Positions from `layout(n, 900, 380)`; host box at the centre. `pulse(e)`: a packet from
    `packetFor(e)` for a device on the map (else ignored) starts now and runs host→device (`down`) or device→host
    (`up`) over 800 ms with its label beside the spoke's midpoint; a `verify` with `ok: false` adds class `flash` to
    the device's node for 1.2 s. One `requestAnimationFrame` loop runs while packets are in flight or any device is
    training (for the ring), and stops otherwise. With `reducedMotion`, no moving dot: the spoke gets class `active`
    and the label shows for 800 ms.
  - `app.js`: `const live = createLiveView($('#live svg'), { now: hostNow, reducedMotion: matchMedia('(prefers-reduced-motion: reduce)').matches })`,
    where `hostNow()` is the expression `elapsed()` already uses (`lastT + (Date.now() - lastArrival) / 1000`, or
    `null` before any event); `live.render(state)` in `render()`; `live.pulse(msg.event)` in the `event` branch
    only (the snapshot's history never animates).
- [ ] **Step 4: Run** — `npm test` in `device/` and `python -m pytest -q -p no:logging` at the root. Expected: all PASS.
  Then look at it: `python -m host.serve configs/spiral-lan.toml`, open the dashboard and two device tabs, and check
  packets, rings, health dots and totals in light and dark themes, and with reduced motion on.
- [ ] **Step 5: Docs.** `docs/plans.md` checklist: `- [x] Build step 5d: live map on the dashboard (host and devices
  as a network map; packets with sizes, phase rings, health dots, bytes moved; new sent event).` `CLAUDE.md`:
  add "the live map (5d)" to the "Also done" line.
- [ ] **Step 6: Commit** — `git add dashboard device/tests/e2e.test.js docs/plans.md CLAUDE.md && git commit -m "feat(dashboard): Live panel: network map with packets, phase rings and health"`
