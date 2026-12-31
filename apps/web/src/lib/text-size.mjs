// The reading sizes, as a share of the normal text size.
export const SIZE_KEY = 'openlearn-text-size';
export const SIZES = [0.9, 1, 1.1, 1.2, 1.35, 1.5];

export function nearestSize(value) {
	const gaps = SIZES.map((size) => Math.abs(size - value));
	return gaps.indexOf(Math.min(...gaps));
}
