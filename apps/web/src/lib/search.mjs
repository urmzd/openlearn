// One search for the whole library. It looks for a title first, then for a
// chapter or section by name, then inside the text. The first two use the
// catalogue, so they answer as the reader types.
import { sectionsOf } from './book-nav.mjs';

const plain = (text) => text.normalize('NFKD').replace(/\p{M}/gu, '').toLocaleLowerCase('en');
export const wordsOf = (text) => plain(text).match(/[\p{L}\p{N}]+/gu) ?? [];

// The last word may still be half typed, so it matches the start of a word. A
// short word must be the whole word: "go" is the language and not "govern", and
// the "per" of "bits per byte" is not "perplexity".
const fits = (word, query, at) => (query[at].length < (at === query.length - 1 ? 3 : 4) ? word === query[at] : word.startsWith(query[at]));
const holds = (text, query) => {
	const words = wordsOf(text);
	return query.every((_, at) => words.some((word) => fits(word, query, at)));
};

export function findTitles(courses, text) {
	const query = wordsOf(text);
	if (!query.length) return [];
	const named = courses.filter((course) => holds(course.title, query));
	return [...named, ...courses.filter((course) => !named.includes(course) && holds(`${course.title} ${course.description}`, query))];
}

// A name that starts with the query comes before one that only contains it.
export function findSections(courses, text) {
	const query = wordsOf(text);
	if (!query.length) return [];
	const phrase = query.join(' ');
	const found = new Map();
	for (const course of courses) {
		for (const lesson of sectionsOf(course)) {
			if (found.has(lesson.url) || !holds(lesson.title, query)) continue;
			const name = wordsOf(lesson.title.replace(/^(?:(?:Chapter|Appendix) \w+:|[A-Z\d]+\.\d+)\s+/, '')).join(' ');
			found.set(lesson.url, { lesson, course, rank: name.startsWith(phrase) ? 0 : name.includes(phrase) ? 1 : 2 });
		}
	}
	return [...found.values()].sort((a, b) => a.rank - b.rank);
}

// The words to mark in a name, as [text, marked] pairs.
export function marked(text, query) {
	const parts = wordsOf(query);
	return text.split(/([\p{L}\p{M}\p{N}]+)/u).filter(Boolean).map((piece) => {
		const [word] = wordsOf(piece);
		return [piece, Boolean(word) && parts.some((_, at) => fits(word, parts, at))];
	});
}

// The text index answers an unknown word with the nearest thing it has, down to
// one letter. A passage counts when a marked word shares a stem with the query.
export function answers(marks, query) {
	const parts = wordsOf(query);
	const shared = (a, b) => { let n = 0; while (n < a.length && a[n] === b[n]) n++; return n; };
	return marks.flatMap(wordsOf).some((word) => parts.some((part) => shared(word, part) >= Math.min(part.length, Math.max(3, Math.ceil(part.length / 2)))));
}

// Where a page of the text index belongs. A page outside the books has no book.
export function ownerOf(courses, url, active) {
	const holdsPage = (course) => course.href === url || course.glossary === url || sectionsOf(course).some((lesson) => lesson.url === url);
	const course = courses.find((item) => item.id === active && holdsPage(item)) ?? courses.find(holdsPage);
	return { course, lesson: course && sectionsOf(course).find((lesson) => lesson.url === url) };
}
