// Keep the screen on while this page trains (Screen Wake Lock API), so a phone's auto-lock doesn't drop it.
// The browser releases the lock whenever the page is hidden; it is asked for again when the page is visible.
// States reported to onChange: 'on', 'released' (page hidden), 'needs-tap' (refused until the user taps),
// 'unsupported' (no API, or the browser won't grant it).

/** Start keeping the screen on. Returns { tap }: call tap() from a click when the state is 'needs-tap'. */
export function keepAwake({ wakeLock = globalThis.navigator?.wakeLock, doc = globalThis.document, onChange = () => {} } = {}) {
  let lock = null;

  async function request() {
    if (!wakeLock) return onChange('unsupported');
    if (doc.visibilityState !== 'visible' || (lock && !lock.released)) return;
    try {
      lock = await wakeLock.request('screen');
      lock.onrelease = () => onChange('released');
      onChange('on');
    } catch (e) {
      onChange(e?.name === 'NotAllowedError' ? 'needs-tap' : 'unsupported');
    }
  }

  doc.addEventListener('visibilitychange', () => { if (doc.visibilityState === 'visible') request(); });
  request();
  return { tap: request };
}
