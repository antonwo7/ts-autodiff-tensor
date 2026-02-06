export function random(min: number, max: number, range: number) {
    const values = []

    for (let i  = 0; i < range; i++) {
        values.push(Math.floor(Math.random()*(max * 100 - min * 100 + 1) + min * 100) / 100)
    }

    return values
}

export function round(num: number) {
    return Math.trunc(num * 100) / 100
}