// Op name -> generator. A generator is (node, metaOf) => { code, refs, numel }.
import { ELEMENTWISE } from './elementwise.js';
import { LAYOUT } from './layout.js';
import { REDUCE } from './reduce.js';

export const KERNELS = { ...ELEMENTWISE, ...LAYOUT, ...REDUCE };
