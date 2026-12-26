// Op name -> generator. A generator is (node, metaOf) => { code, refs, numel }, or for a multi-output op
// (graph version 2) an array of those, each with `out`: the index in node.outs that its kernel writes.
import { CONV } from './conv.js';
import { ELEMENTWISE } from './elementwise.js';
import { INDEXING } from './indexing.js';
import { LAYOUT } from './layout.js';
import { MATRIX } from './matrix.js';
import { NORM } from './norm.js';
import { REDUCE } from './reduce.js';
import { SCAN } from './scan.js';

export const KERNELS = { ...ELEMENTWISE, ...LAYOUT, ...REDUCE, ...MATRIX, ...INDEXING, ...CONV, ...NORM, ...SCAN };
