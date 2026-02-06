import Value from "./class/value";

const xy = [[0,1],[1,3],[2,5],[3,7]]

let w = new Value(2, undefined, 'w')
let b = new Value(0, undefined, 'b')

let itCount = 20

const lr = 0.05

for (let iter = 0; iter < itCount; iter++) {
    let totalLoss = new Value(0)
    
    for (let [xData, yData] of xy) {
        let x = new Value(xData, undefined, 'x')
        let y = new Value(yData, undefined, 'y')

        let pred = w.mul(x).add(b)
        let diff = pred.sub(y)
        let loss = diff.pow(2)

        totalLoss = totalLoss.add(loss)
    }

    totalLoss.backward()

    w.data -= lr * w.grad
    b.data -= lr * b.grad

    console.log(`${iter + 1}. totalLoss = ${totalLoss.data}`)
    console.log(`iter, totalLoss, w, b: `, iter, totalLoss.data, w.data, b.data)
}