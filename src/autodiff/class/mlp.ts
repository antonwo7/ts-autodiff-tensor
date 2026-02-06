import Layer from "./layer";
import Value from "./value";

export default class MLP {
    layers: Layer[] = []
    sizes: number[] = []

    constructor(sizes: number[]) {
        this.sizes = sizes

        for (let i = 1; i < sizes.length; i++) {
            this.layers.push(new Layer(sizes[i - 1], sizes[i], i < sizes.length - 1))
        }
    }

    forward(xx: number[]): Value {
        let values: Value[] = xx.map((x: number, i: number) => new Value(x, undefined, `x${i}`))
        for (let i = 0; i < this.layers.length; i++) {
            values = this.layers[i].forward(values)
        }

        if (values.length !== 1) {
            throw Error('The last layer has more than one out')
        }

        return values[0]
    }

    parameters(): Value[] {
        return this.layers.reduce((acc: Value[], layer: Layer) => {
            return [...acc, ...layer.parameters()]
        }, [])
    }
}