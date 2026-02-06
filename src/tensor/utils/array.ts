export function unique<T>(a: T[]): T[] {
	return [...new Set(a)]
}

export function hasDublicate(a: any[]): boolean {
	for (let i = 0; i < a.length; i++) {
		if (a.indexOf(a[i]) !== i) return true
	}
	return false
}

export function sortNumbers(ar: number[]): number[] {
	return ar.sort((a, b) => (a < b ? -1 : 1))
}

export function arraysEqual(a: any[], b: any[]): boolean {
	if (a.length !== b.length) return false
	for (let i = 0; i < a.length; i++) {
		if (a[i] !== b[i]) return false
	}
	return true
}
