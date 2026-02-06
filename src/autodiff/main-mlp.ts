import MLP from "./class/mlp"
import Value from "./class/value"
import {random, round} from "./utils"

const lr = 0.01
const itCount = 10000

const dataset: [[number, number], number][] = [
    [[0, 0], 0],
    [[0, 1], 1],
    [[1, 0], 1],
    [[1, 1], 0]
]

const mlp = new MLP([2, 8, 8, 1])

console.log('mlp.length: ', mlp.parameters().length)

for (let iter = 0; iter < itCount; iter++) {
    for (let p of mlp.parameters()) p.grad = 0

    let totalLoss = new Value(0)
        
    for (let [x, yData] of dataset) {
        let y = new Value(yData, undefined, 'y')

        let pred = mlp.forward([x[0], x[1]])
        let diff = pred.sub(y)
        let loss = diff.pow(2)

        totalLoss = totalLoss.add(loss)
    }

    if ((iter + 1) % 1000 === 0) console.log(`${iter + 1}. totalLoss = ${round(totalLoss.data)}`)

    totalLoss.backward()

    for (let p of mlp.parameters()) p.data -= lr * p.grad
}

for (let [x, yData] of dataset) {
    let pred = mlp.forward([x[0], x[1]])
    console.log(`pred.data: `, round(pred.data))
}