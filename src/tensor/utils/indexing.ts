import { Tensor } from "../classes/tensor";

export function iterateIndices(
  shape: number[],
  fn: (idx: number[]) => void
): void {
  for (let i = 0; i < shape.length; i++) {
    const d = shape[i];
    if (!Number.isInteger(d) || d < 0) {
      throw new Error(`Invalid shape at dim ${i}: ${d}`);
    }
    if (d === 0) return; 
  }

  if (shape.length === 0) {
    fn([]);
    return;
  }

  const idx = new Array<number>(shape.length).fill(0)

  while (true) {
    fn(idx);

    let dim = shape.length - 1;
    while (dim >= 0) {
      idx[dim]++;

      if (idx[dim] < shape[dim]) {
        break;
      }

      idx[dim] = 0;
      dim--;
    }

    if (dim < 0) return;
  }
}

export function numel(shape: number[]): number {
  return shape.reduce((acc, cur) => acc * cur, 1)
}

export function computeDefaultStrides(shape: number[]): number[] {
    if (!shape.length) return []

    const strides = []

    let mul = 1

    for (let i = shape.length - 1; i >= 0; i--) {
        strides.unshift(mul)
        mul *= shape[i]
    }

    return strides
}

export function indexToOffset (idxs: number[], strides: number[], offset: number) {
    if (idxs.length !== strides.length) {
        throw new RangeError('Indexes length must be the same as strides length')
    }
    if (idxs.some(cur => !Number.isInteger(cur) || cur < 0)) {
        throw new RangeError('Indexes must be non-negative integers')
    }
    return offset + idxs.reduce((acc, cur, i) => acc + cur * strides[i], 0)
}