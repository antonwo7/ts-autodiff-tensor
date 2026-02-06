import { arraysEqual } from '../utils/array'
import { ones, shapeEquals } from '../utils/factory'
import { computeDefaultStrides, indexToOffset, numel } from '../utils/indexing'

export class Tensor {
	data: Float32Array
	offset: number = 0
	shape: number[]
	strides: number[]
	size: number = 0
	requiresGrad: boolean = false
	grad: Tensor | null = null
	parents: Tensor[] = []

	backwardFn: ((outGrad: Tensor) => void) | null = null

	constructor(data: Float32Array, shape: number[], strides?: number[], offset?: number) {
		this.data = data
		this.shape = shape
		this.strides = strides ?? computeDefaultStrides(shape)
		this.offset = offset ?? 0
		this.size = numel(this.shape)
	}

	backward(outGrad?: Tensor): void {
		const isScalar = numel(this.shape) === 1

		if (outGrad === undefined) {
			if (!isScalar) {
				throw new RangeError('backward() for non-scalar output requires outGrad with the same shape')
			}
			this.grad = ones(this.shape)
		} else {
			if (!shapeEquals(outGrad.shape, this.shape)) {
				throw new RangeError('outGrad shape must match output shape')
			}
			this.grad = outGrad
		}

		const topo: Tensor[] = []
		const visited = new Set<Tensor>()

		const visit = (node: Tensor) => {
			if (visited.has(node)) return
			visited.add(node)
			for (const p of node.parents) visit(p)
			topo.push(node)
		}

		visit(this)

		for (let i = topo.length - 1; i >= 0; i--) {
			const node = topo[i]
			if (node.grad === null) continue
			if (node.backwardFn === null) continue
			node.backwardFn(node.grad)
		}
	}

	isLeaf(): boolean {
		return this.parents.length === 0
	}

	isContiguous(): boolean {
		return arraysEqual(computeDefaultStrides(this.shape), this.strides)
	}

	numel(shape: number[]): number {
		return numel(shape)
	}

	computeDefaultStrides(shape: number[]): number[] {
		return computeDefaultStrides(shape)
	}

	indexToOffset(idxs: number[]) {
		return indexToOffset(idxs, this.strides, this.offset)
	}

	contiguous(): Tensor {
		if (this.isContiguous() === true) return this
		const tensor = new Tensor([], this.shape, computeDefaultStrides(this.shape), 0)
	}
}
