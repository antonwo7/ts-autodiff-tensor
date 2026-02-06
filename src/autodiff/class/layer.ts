import Neuron from "./neuron";
import Value from "./value";

export default class Layer {
    neurons: Neuron[]

    constructor(nin: number, nout: number, nonlin: boolean = false) {
        this.neurons = Array.from({length: nout}, () => new Neuron(nin, nonlin))
    }

    forward(x: Value[]): Value[] {
        return this.neurons.map((neuron: Neuron) => neuron.forward(x))
    }

    parameters(): Value[] {
        return this.neurons.reduce((acc: Value[], n: Neuron) => [...acc, ...n.parameters()], [])
    }
}