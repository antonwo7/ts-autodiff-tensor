import { Tensor } from '../classes/tensor'
import { hasDublicate, sortNumbers } from './array'
import { prng } from './generator'
import { computeDefaultStrides, indexToOffset, numel } from './indexing'

export function tensor(array: Float32Array, shape?: number[]): Tensor {
	if (!shape) {
		shape = [array.length]
	}
	if (numel(shape) !== array.length) {
		throw new RangeError('Out of range')
	}

	const strides = computeDefaultStrides(shape)

	return new Tensor(array, shape, strides, 0)
}

export function zeros(shape: number[]) {
	const n = numel(shape)
	const data = new Float32Array(n).fill(0)

	return new Tensor(data, shape, computeDefaultStrides(shape), 0)
}

export function ones(shape: number[]) {
	const n = numel(shape)
	const data = new Float32Array(n).fill(1)

	return new Tensor(data, [...shape], computeDefaultStrides(shape), 0)
}

export function arange(n: number) {
	const array: number[] = []

	let t = 0
	while (t < n) {
		array.push(t)
		t++
	}

	return array
}

export function randn(shape: number[], seed: number) {
	const n = numel(shape)
	const array: number[] = []

	let t = 1

	while (t <= n) {
		const U1: number = !seed ? Math.random() || 0.00001 : prng(seed).next().value
		const U2: number = !seed ? Math.random() || 0.00001 : prng(seed).next().value

		const Q = Math.PI * U2
		const R = Math.sqrt(-2 * Math.log10(U1))

		array.push(R * Math.cos(Q))

		if (t < n) {
			array.push(R * Math.sin(Q))
		}

		t++
	}

	return array
}

export function transpose(t: Tensor, perm?: number[]): Tensor {
	if (t.shape.length !== perm?.length) {
		throw new RangeError('Shaped must have iqual length')
	}
	const shape = perm.map(el => t.shape[el])
	const strides = perm.map(el => t.strides[el])
	const outTensor = new Tensor(t.data, shape, strides, t.offset)
	outTensor.requiresGrad = t.requiresGrad

	return outTensor
}

export function alignShape(aShape: number[], bShape: number[]): [number[], number[], number] {
	const max = Math.max(aShape.length, bShape.length)

	const aOutShape = aShape.length < max ? new Array(max - aShape.length).fill(1).concat(aShape) : [...aShape]
	const bOutShape = bShape.length < max ? new Array(max - bShape.length).fill(1).concat(bShape) : [...bShape]

	return [aOutShape, bOutShape, max]
}

export function alignStrides(aStride: number[], bStride: number[], rank: number): [number[], number[]] {
	const aAlignedStride = aStride.length < rank ? new Array(rank - aStride.length).fill(0).concat(aStride) : [...aStride]
	const bAlignedStride = bStride.length < rank ? new Array(rank - bStride.length).fill(0).concat(bStride) : [...bStride]

	return [aAlignedStride, bAlignedStride]
}

export function shapeEquals(a: number[], b: number[]) {
	return a.length === b.length && a.every((v, i) => v === b[i])
}

export function broadcastShapes(aShape: number[], bShape: number[]): [number[], number[], number[]] {
	const alignShapes = alignShape(aShape, bShape)

	const aOutShape: number[] = alignShapes[0]
	const bOutShape: number[] = alignShapes[1]
	const max: number = alignShapes[2]

	const res: number[] = []

	for (let i = 0; i < max; i++) {
		const aDim = aOutShape[i]
		const bDim = bOutShape[i]

		if (!Number.isInteger(aDim) || aDim <= 0) {
			throw new RangeError(`broadcastShapes: invalid aShape dimension at axis ${i}: ${aDim}. ` + `Shape must contain positive integers. aShape=${JSON.stringify(aShape)}`)
		}

		if (!Number.isInteger(bDim) || bDim <= 0) {
			throw new RangeError(`broadcastShapes: invalid bShape dimension at axis ${i}: ${bDim}. ` + `Shape must contain positive integers. bShape=${JSON.stringify(bShape)}`)
		}

		if (aDim !== bDim && aDim !== 1 && bDim !== 1) {
			throw new RangeError(`broadcastShapes: shapes are not broadcastable at axis ${i}: ` + `${aDim} vs ${bDim}. aShape=${JSON.stringify(aShape)}, bShape=${JSON.stringify(bShape)}`)
		}

		res.push(Math.max(aDim, bDim))
	}

	return [res, aOutShape, bOutShape]
}

export function sum(tensor: Tensor, axis?: number | number[], keepDims = false) {
	const rank = tensor.shape.length

	let outShape: number[] = []
	let axisNorm: number[] = []

	const axisRangeHint = `Valid axis values are integers in [-${rank}, ${rank - 1}] for tensor rank=${rank}.`

	// 1) Normalize axis input to an array of axes (axisNorm)
	if (axis === undefined) {
		axisNorm = Array.from({ length: rank }, (_, i) => i)
	} else if (Array.isArray(axis)) {
		axisNorm = [...axis]
	} else if (Number.isInteger(axis)) {
		axisNorm = [axis as number]
	} else {
		throw new RangeError('Axis must be an integer, an array of integers, or undefined.')
	}

	// 2) Validate + normalize + compute outShape
	if (axisNorm.length === 0) {
		// "reduce over nothing" => identity
		outShape = [...tensor.shape]
	} else {
		if (axisNorm.some(a => !Number.isInteger(a))) {
			throw new RangeError(`Axis must contain only integers. ${axisRangeHint}`)
		}

		// normalize negatives
		axisNorm = axisNorm.map(a => (a < 0 ? rank + a : a))

		// range check after normalization
		if (axisNorm.some(a => a < 0 || a >= rank)) {
			throw new RangeError(`Axis is out of range. ${axisRangeHint}`)
		}

		// duplicates after normalization
		if (hasDublicate(axisNorm)) {
			throw new RangeError('Axis contains duplicates (after normalization).')
		}

		axisNorm = sortNumbers(axisNorm)

		outShape = keepDims ? tensor.shape.map((dim, i) => (axisNorm.includes(i) ? 1 : dim)) : tensor.shape.filter((_, i) => !axisNorm.includes(i))
	}

	// 3) Allocate output data
	const size = outShape.reduce((acc, cur) => acc * cur, 1)
	const outData: Float32Array = new Float32Array(size)

	// 4) Compute keep axes (axes that remain)
	const keepAxes: number[] = []
	for (let i = 0; i < rank; i++) {
		if (!axisNorm.includes(i)) keepAxes.push(i)
	}

	// 5) Fill outData
	for (let outPos = 0; outPos < size; outPos++) {
		// 5.1) outPos -> outIndex (multi-index for outShape)
		const outIndex = new Array(outShape.length)
		let t = outPos
		for (let ax = outShape.length - 1; ax >= 0; ax--) {
			outIndex[ax] = t % outShape[ax]
			t = Math.floor(t / outShape[ax])
		}

		// 5.2) Build base inIndex (multi-index for input tensor)
		const inIndex = new Array(rank).fill(0)

		if (keepDims) {
			// outIndex length == rank
			for (let k = 0; k < rank; k++) {
				if (!axisNorm.includes(k)) inIndex[k] = outIndex[k]
			}
		} else {
			// outIndex length == keepAxes.length
			for (let j = 0; j < keepAxes.length; j++) {
				const axisIn = keepAxes[j]
				inIndex[axisIn] = outIndex[j]
			}
		}

		// 5.3) If no reduction axes: just copy the single referenced value
		if (axisNorm.length === 0) {
			const off = indexToOffset(inIndex, tensor.strides, tensor.offset)
			outData[outPos] = tensor.data[off]
			continue
		}

		// 5.4) Reduce over axisNorm using an "odometer" over reduceIndex
		let sumVal = 0
		const reduceIndex = new Array(axisNorm.length).fill(0)

		while (true) {
			// apply reduceIndex into inIndex on reduction axes
			for (let r = 0; r < axisNorm.length; r++) {
				inIndex[axisNorm[r]] = reduceIndex[r]
			}

			const off = indexToOffset(inIndex, tensor.strides, tensor.offset)
			sumVal += tensor.data[off]

			// increment reduceIndex
			let carryPos = axisNorm.length - 1
			while (carryPos >= 0) {
				const ax = axisNorm[carryPos]
				reduceIndex[carryPos] += 1

				if (reduceIndex[carryPos] < tensor.shape[ax]) {
					break
				}

				// overflow -> reset and carry left
				reduceIndex[carryPos] = 0
				carryPos -= 1
			}

			// if we carried past the leftmost digit, we're done
			if (carryPos < 0) break
		}

		outData[outPos] = sumVal
	}

	// 6) Build output strides (dense/contiguous) and return Tensor
	const outStrides: number[] = (() => {
		if (outShape.length === 0) return []
		const s = new Array(outShape.length)
		s[outShape.length - 1] = 1
		for (let i = outShape.length - 2; i >= 0; i--) {
			s[i] = s[i + 1] * outShape[i + 1]
		}
		return s
	})()

	const outTensor = new Tensor(outData, outShape, outStrides, 0)
	outTensor.requiresGrad = tensor.requiresGrad

	return outTensor
}

export function mean(tensor: Tensor, axis?: number | number[], keepDims = false) {
	const rank = tensor.shape.length

	let outShape: number[] = []
	let axisNorm: number[] = []

	const axisRangeHint = `Valid axis values are integers in [-${rank}, ${rank - 1}] for tensor rank=${rank}.`

	// 1) Normalize axis input to an array of axes (axisNorm)
	if (axis === undefined) {
		axisNorm = Array.from({ length: rank }, (_, i) => i)
	} else if (Array.isArray(axis)) {
		axisNorm = [...axis]
	} else if (Number.isInteger(axis)) {
		axisNorm = [axis as number]
	} else {
		throw new RangeError('Axis must be an integer, an array of integers, or undefined.')
	}

	// 2) Validate + normalize + compute outShape
	if (axisNorm.length === 0) {
		// "reduce over nothing" => identity
		outShape = [...tensor.shape]
	} else {
		if (axisNorm.some(a => !Number.isInteger(a))) {
			throw new RangeError(`Axis must contain only integers. ${axisRangeHint}`)
		}

		// normalize negatives
		axisNorm = axisNorm.map(a => (a < 0 ? rank + a : a))

		// range check after normalization
		if (axisNorm.some(a => a < 0 || a >= rank)) {
			throw new RangeError(`Axis is out of range. ${axisRangeHint}`)
		}

		// duplicates after normalization
		if (hasDublicate(axisNorm)) {
			throw new RangeError('Axis contains duplicates (after normalization).')
		}

		axisNorm = sortNumbers(axisNorm)

		outShape = keepDims ? tensor.shape.map((dim, i) => (axisNorm.includes(i) ? 1 : dim)) : tensor.shape.filter((_, i) => !axisNorm.includes(i))
	}

	// 3) Allocate output data
	const size = outShape.reduce((acc, cur) => acc * cur, 1)
	const outData: Float32Array = new Float32Array(size)

	// 4) Compute keep axes (axes that remain)
	const keepAxes: number[] = []
	for (let i = 0; i < rank; i++) {
		if (!axisNorm.includes(i)) keepAxes.push(i)
	}

	let count = tensor.shape.reduce((acc, cur, index) => (axisNorm.includes(index) ? cur * acc : acc), 1)

	// 5) Fill outData
	for (let outPos = 0; outPos < size; outPos++) {
		// 5.1) outPos -> outIndex (multi-index for outShape)
		const outIndex = new Array(outShape.length)
		let t = outPos
		for (let ax = outShape.length - 1; ax >= 0; ax--) {
			outIndex[ax] = t % outShape[ax]
			t = Math.floor(t / outShape[ax])
		}

		// 5.2) Build base inIndex (multi-index for input tensor)
		const inIndex = new Array(rank).fill(0)

		if (keepDims) {
			// outIndex length == rank
			for (let k = 0; k < rank; k++) {
				if (!axisNorm.includes(k)) inIndex[k] = outIndex[k]
			}
		} else {
			// outIndex length == keepAxes.length
			for (let j = 0; j < keepAxes.length; j++) {
				const axisIn = keepAxes[j]
				inIndex[axisIn] = outIndex[j]
			}
		}

		// 5.3) If no reduction axes: just copy the single referenced value
		if (axisNorm.length === 0) {
			const off = indexToOffset(inIndex, tensor.strides, tensor.offset)
			outData[outPos] = tensor.data[off]
			continue
		}

		// 5.4) Reduce over axisNorm using an "odometer" over reduceIndex
		let sumVal = 0
		const reduceIndex = new Array(axisNorm.length).fill(0)

		while (true) {
			// apply reduceIndex into inIndex on reduction axes
			for (let r = 0; r < axisNorm.length; r++) {
				inIndex[axisNorm[r]] = reduceIndex[r]
			}

			const off = indexToOffset(inIndex, tensor.strides, tensor.offset)
			sumVal += tensor.data[off]

			// increment reduceIndex
			let carryPos = axisNorm.length - 1
			while (carryPos >= 0) {
				const ax = axisNorm[carryPos]
				reduceIndex[carryPos] += 1

				if (reduceIndex[carryPos] < tensor.shape[ax]) {
					break
				}

				// overflow -> reset and carry left
				reduceIndex[carryPos] = 0
				carryPos -= 1
			}

			// if we carried past the leftmost digit, we're done
			if (carryPos < 0) break
		}

		outData[outPos] = sumVal / count
	}

	// 6) Build output strides (dense/contiguous) and return Tensor
	const outStrides: number[] = (() => {
		if (outShape.length === 0) return []
		const s = new Array(outShape.length)
		s[outShape.length - 1] = 1
		for (let i = outShape.length - 2; i >= 0; i--) {
			s[i] = s[i + 1] * outShape[i + 1]
		}
		return s
	})()

	const outTensor = new Tensor(outData, outShape, outStrides, 0)
	outTensor.requiresGrad = tensor.requiresGrad

	return outTensor
}

export function matmul(a: Tensor, b: Tensor): Tensor {
	if (a.shape.length !== 2 || b.shape.length !== 2) throw new RangeError('Matmul expects 2D tensors')
	if (a.shape[1] !== b.shape[0]) throw new RangeError('Shape mismatch: (M,K) x (K2,N)… K must equal K2')

	const outShape = [a.shape[0], b.shape[1]]

	const outTensor = zeros(outShape)
	outTensor.requiresGrad = a.requiresGrad || b.requiresGrad

	for (let i = 0; i < outShape[0]; i++) {
		for (let j = 0; j < outShape[1]; j++) {
			let sum = 0
			for (let t = 0; t < a.shape[1]; t++) {
				const aIndx = indexToOffset([i, t], a.strides, a.offset)
				const bIndx = indexToOffset([t, j], b.strides, b.offset)
				sum += a.data[aIndx] * b.data[bIndx]
			}
			const outIndx = indexToOffset([i, j], outTensor.strides, outTensor.offset)
			outTensor.data[outIndx] = sum
		}
	}

	return outTensor
}
