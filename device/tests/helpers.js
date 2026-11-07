// Node-side test utilities (no GPU): read fixtures from the repo.
import { readFileSync } from 'node:fs';

import { decodeTensorSet } from '../encoding.js';

const ROOT = new URL('../../', import.meta.url);

export function fixture(path) {
  return readFileSync(new URL(path, ROOT));
}

/** Every input/node tensor of one spiral probe step, recorded by M3. */
export function loadEnv() {
  return decodeTensorSet(fixture('fixtures/kernels/spiral_probe/env.wgts'));
}
