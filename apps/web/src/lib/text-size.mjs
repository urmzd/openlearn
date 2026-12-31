// The steps of the reader's text size, as a share of the default.
export const SCALES = [0.85, 0.92, 1, 1.1, 1.2, 1.35, 1.5];
export function nextScale(current, step) {
	const nearest = SCALES.reduce((best, scale, i) => (Math.abs(scale - current) < Math.abs(SCALES[best] - current) ? i : best), 0);
	return SCALES[Math.min(SCALES.length - 1, Math.max(0, nearest + step))];
}
