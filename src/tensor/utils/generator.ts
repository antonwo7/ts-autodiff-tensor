export function* prng(state: number): Generator<number, never, unknown> {
    const m = 2 ** 32
    const a = 1664525
    const c = 1013904223
    state = state >>> 0

    while (true) {
        state = ((a * state + c) % m) >>> 0
        if (state === 0) state = 1
        yield state / m
    }
}