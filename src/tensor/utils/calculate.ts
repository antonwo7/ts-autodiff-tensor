import { Tensor } from '../classes/tensor'
import { broadcastShapes, zeros } from './factory'

enum Operation {
	mul = '*',
	div = '/',
	sum = '+',
	sub = '-',
	neg = 'neg',
	exp = 'exp',
	log = 'log',
	relu = 'relu',
	sigmoid = 'sigmoid',
	tanh = 'tanh'
}

function doOperate(op: Operation, a: number, b?: number): number {
	if (op === Operation.sum) return a + (b || 0)
	if (op === Operation.sub) return a - (b || 0)
	if (op === Operation.mul) return a * (b || 1)
	if (op === Operation.div) return a / (b || 1)
	if (op === Operation.neg) return a * -1
	if (op === Operation.exp) return Math.exp(a)
	if (op === Operation.log) return Math.log(a)
	if (op === Operation.relu) return Math.max(0, a)
	if (op === Operation.sigmoid) return 1 / (1 + Math.exp(-a))
	if (op === Operation.tanh) return Math.tanh(a)

	throw new RangeError('Operation unknown')
}

type BinaryOp = Operation.sum | Operation.sub | Operation.mul | Operation.div
type UnaryOp = Operation.neg | Operation.exp | Operation.log | Operation.relu | Operation.sigmoid | Operation.tanh

type UnaryGradFn = (g: number, av: number) => number
type BinaryGradFn = (g: number, av: number, bv: number) => [number, number]
type GradFns = {
	[Operation.sum]: BinaryGradFn
	[Operation.sub]: BinaryGradFn
	[Operation.mul]: BinaryGradFn
	[Operation.div]: BinaryGradFn
	[Operation.neg]: UnaryGradFn
	[Operation.exp]: UnaryGradFn
	[Operation.log]: UnaryGradFn
	[Operation.relu]: UnaryGradFn
	[Operation.sigmoid]: UnaryGradFn
	[Operation.tanh]: UnaryGradFn
}

const grads: GradFns = {
	[Operation.sum]: (g, av, bv) => [g, g],
	[Operation.sub]: (g, av, bv) => [g, -g],
	[Operation.mul]: (g, av, bv) => [g * bv, g * av],
	[Operation.div]: (g, av, bv) => [g / bv, (-g * av) / (bv * bv)],
	[Operation.neg]: (g, av) => g * -1,
	[Operation.exp]: (g, av) => g * Math.exp(av),
	[Operation.log]: (g, av) => g * (1 / av),
	[Operation.relu]: (g, av) => (av > 0 ? g : 0),
	[Operation.sigmoid]: (g, av) => {
		const s = 1 / (1 + Math.exp(-av))
		return g * s * (1 - s)
	},
	[Operation.tanh]: (g, av) => {
		const t = Math.tanh(av)
		return g * (1 - t * t)
	}
}

function ensureGrad(t: Tensor): Tensor {
	if (t.grad === null) {
		t.grad = zeros(t.shape)
	}
	return t.grad
}

export function binaryOperation(op: BinaryOp, a: Tensor, b: Tensor): Tensor {
	const shapes = broadcastShapes(a.shape, b.shape)
	const outShape = shapes[0]
	const aAligned = shapes[1]
	const bAligned = shapes[2]

	const rank = outShape.length

	const size = outShape.reduce((acc, cur) => acc * cur, 1)
	const outTensor = zeros(outShape)

	const aPad = rank - a.strides.length
	const bPad = rank - b.strides.length

	const outOffsets: number[] = []
	const aOffsets: number[] = []
	const bOffsets: number[] = []

	for (let i = 0; i < size; i++) {
		let outOffset = outTensor.offset
		let aOffset = a.offset
		let bOffset = b.offset

		let t = i

		for (let axis = rank - 1; axis >= 0; axis--) {
			const idx = t % outShape[axis]

			outOffset += idx * outTensor.strides[axis]

			const aIdx = aAligned[axis] === 1 ? 0 : idx
			const bIdx = bAligned[axis] === 1 ? 0 : idx

			const aStride = axis < aPad ? 0 : a.strides[axis - aPad]
			const bStride = axis < bPad ? 0 : b.strides[axis - bPad]

			aOffset += aIdx * aStride
			bOffset += bIdx * bStride

			t = Math.floor(t / outShape[axis])
		}

		outOffsets[i] = outOffset
		aOffsets[i] = aOffset
		bOffsets[i] = bOffset

		outTensor.data[outOffset] = doOperate(op, a.data[aOffset], b.data[bOffset])
	}

	outTensor.requiresGrad = a.requiresGrad || b.requiresGrad

	const rule = grads[op]

	if (outTensor.requiresGrad) {
		outTensor.parents = [a, b]
		outTensor.backwardFn = (outGrad: Tensor) => {
			if (a.requiresGrad && a.grad == null) a.grad = zeros(a.shape)
			if (b.requiresGrad && b.grad == null) b.grad = zeros(b.shape)

			for (let i = 0; i < size; i++) {
				const g = outGrad.data[outOffsets[i]]
				const av = a.data[aOffsets[i]]
				const bv = b.data[bOffsets[i]]

				const [ga, gb] = rule(g, av, bv)

				if (a.requiresGrad) a.grad!.data[aOffsets[i]] += ga
				if (b.requiresGrad) b.grad!.data[bOffsets[i]] += gb
			}
		}
	}

	return outTensor
}

export function add(a: Tensor, b: Tensor) {
	return binaryOperation(Operation.sum, a, b)
}

export function sub(a: Tensor, b: Tensor) {
	return binaryOperation(Operation.sub, a, b)
}

export function div(a: Tensor, b: Tensor) {
	return binaryOperation(Operation.div, a, b)
}

export function mul(a: Tensor, b: Tensor) {
	return binaryOperation(Operation.mul, a, b)
}

export function unaryOperation(op: UnaryOp, a: Tensor): Tensor {
	const size = a.shape.reduce((acc, cur) => acc * cur, 1)
	const outTensor = zeros(a.shape)
	outTensor.requiresGrad = a.requiresGrad

	const rank = a.shape.length

	const aPad = rank - a.strides.length

	const outOffsets: number[] = []
	const aOffsets: number[] = []

	for (let i = 0; i < size; i++) {
		let outOffset = outTensor.offset
		let aOffset = a.offset

		let t = i

		for (let axis = rank - 1; axis >= 0; axis--) {
			const idx = t % a.shape[axis]

			outOffset += idx * outTensor.strides[axis]

			const aStride = axis < aPad ? 0 : a.strides[axis - aPad]
			aOffset += idx * aStride

			t = Math.floor(t / a.shape[axis])
		}

		outOffsets[i] = outOffset
		aOffsets[i] = aOffset

		outTensor.data[outOffset] = doOperate(op, a.data[aOffset])
	}

	const rule = grads[op]

	if (outTensor.requiresGrad) {
		outTensor.parents = [a]
		outTensor.backwardFn = (outGrad: Tensor) => {
			if (a.grad == null) a.grad = zeros(a.shape)

			for (let i = 0; i < size; i++) {
				const g = outGrad.data[outOffsets[i]]
				const av = a.data[aOffsets[i]]

				const ga = rule(g, av)

				a.grad!.data[aOffsets[i]] += ga
			}
		}
	}

	return outTensor
}

export function neg(a: Tensor) {
	return unaryOperation(Operation.neg, a)
}

export function exp(a: Tensor) {
	return unaryOperation(Operation.exp, a)
}

export function log(a: Tensor) {
	return unaryOperation(Operation.log, a)
}

export function relu(a: Tensor) {
	return unaryOperation(Operation.relu, a)
}

export function sigmoid(a: Tensor) {
	return unaryOperation(Operation.sigmoid, a)
}

export function tanh(a: Tensor) {
	return unaryOperation(Operation.tanh, a)
}
