import {random} from "../utils"
import Value from "./value"

export default class Neuron {
    w: Value[]
    b: Value
    nin: number
    nonlin: boolean

    constructor(nin: number, nonlin: boolean) {
        this.nin = nin
        this.nonlin = nonlin
        this.w = random(-1, 1, nin).map((r: number) => new Value(r))
        this.b = new Value(0)
    }

    forward(x: Value[]): Value {
        const sum: Value = x.reduce((cur, acc, i) => {
            return cur.add(acc.mul(this.w[i]))
        }, this.b)

        return this.nonlin ? sum.relu() : sum
    }

    parameters(): Value[] {
        return [...this.w, this.b]
    }
}