// Op name -> generator. A generator is (node, metaOf) => { code, refs, numel }.
import { ELEMENTWISE } from './elementwise.js';

export const KERNELS = { ...ELEMENTWISE };
