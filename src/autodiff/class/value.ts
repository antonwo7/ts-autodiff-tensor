import type { Prev } from "../types"

export default class Value {
    public data: number
    public grad: number = 0
    private prev?: Prev
    private op?: string
    public backwardFn: () => void = () => {}
    public label?: string

    constructor(data: number, prev?: Prev, op?: string, label?: string) {
        this.data = data
        if (prev !== undefined) this.prev = prev
        if (op !== undefined) this.op = op
        if (label !== undefined) this.label = label
    }

    private normalize(value: Value | number): Value {
        return !(value instanceof Value) ? new Value(value) : value
    }

    add(rowValue: Value | number): Value {
        const value = this.normalize(rowValue)

        const res = new Value(this.data + value.data, new Set([this, value]), 'add')

        res.backwardFn = () => {
            this.grad += 1 * res.grad
            value.grad += 1 * res.grad
        }
        return res
    }

    mul(rowValue: Value | number): Value {
        const value = this.normalize(rowValue)

        const res = new Value(this.data * value.data, new Set([this, value]), 'mul')

        res.backwardFn = () => {
            this.grad += value.data * res.grad
            value.grad += this.data * res.grad
        }
    
        return res
    }

    relu(): Value {
        const res = new Value(this.data <= 0 ? 0 : this.data, new Set([this]), 'relu')

        res.backwardFn = () => {
            this.grad += this.data > 0 
                ? 1 * res.grad
                : 0 * res.grad
        }

        return res
    }

    private buildTopo(v: Value, visited: Set<Value>, topo: Value[]) {
        if (visited.has(v)) return;
        visited.add(v)

        if (v.prev && v.prev.size) {
            for (const p of v.prev) {
                this.buildTopo(p, visited, topo)
            }
        }

        topo.push(v)
    }

    public backward() {
        const topo = this.reset()

        this.grad = 1

        for (let i = topo.length - 1; i >= 0; i--) {
            if (topo[i]?.backwardFn !== undefined) topo[i].backwardFn()
        }
    }

    public reset(): Value[] {
        const topo: Value[] = []
        const visited = new Set<Value>()

        this.buildTopo(this, visited, topo)

        for (const node of topo) {
            node.grad = 0
        }

        return topo
    }

    private neg(): Value {
        const res = new Value(this.data * -1, new Set([this]), 'neg')

        res.backwardFn = () => {
            this.grad += -1 * res.grad
        }

        return res
    }

    public sub(rowValue: Value | number): Value {
        return this.add(this.normalize(rowValue).neg())
    }

    public pow(k: number): Value {
        const res = new Value(this.data ** k, new Set([this]), 'pow')

        res.backwardFn = () => {
            this.grad += (k * (this.data ** (k - 1))) * res.grad
        }
    
        return res
    }
}