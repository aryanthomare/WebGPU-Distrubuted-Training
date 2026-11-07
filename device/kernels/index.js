// Op name -> generator. A generator is (node, metaOf) => { code, refs, numel }.
import { ELEMENTWISE } from './elementwise.js';
import { INDEXING } from './indexing.js';
import { LAYOUT } from './layout.js';
import { MATRIX } from './matrix.js';
import { REDUCE } from './reduce.js';

export const KERNELS = { ...ELEMENTWISE, ...LAYOUT, ...REDUCE, ...MATRIX, ...INDEXING };
