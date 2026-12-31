// Where the reader stopped in each book, so it opens there again. A place is a
// block of a section and how far into it the reader was. That holds when the
// text size, the font or the screen changes, and a scroll offset does not.
export const PLACES_KEY = 'openlearn-places';
export const CONTINUE = '#continue';

// `boxes` are the tops and heights of a section's blocks on the screen.
export function placeIn(boxes, line = 64) {
	const block = boxes.findIndex(({ top, height }) => height > 0 && top + height > line);
	if (block < 0) return { block: Math.max(0, boxes.length - 1), share: 0 };
	const { top, height } = boxes[block];
	return { block, share: Math.max(0, Math.min(1, (line - top) / height)) };
}

// The scroll distance that puts a place back at the same line.
export const distanceTo = ({ top, height }, share, line = 64) => top + height * share - line;

export function readPlaces(storage) {
	try {
		const places = JSON.parse(storage.getItem(PLACES_KEY)) ?? {};
		return typeof places === 'object' && !Array.isArray(places) ? places : {};
	} catch { return {}; }
}

export function savePlace(storage, book, place) {
	try { storage.setItem(PLACES_KEY, JSON.stringify({ ...readPlaces(storage), [book]: place })); } catch { /* Storage is optional. */ }
}

// The link back to a book's place, or undefined when the reader has none.
export function resumeLink(places, book) {
	const url = places[book]?.url;
	return typeof url === 'string' && /^\/[^/]/.test(url) ? url + CONTINUE : undefined;
}
