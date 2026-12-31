// A book's front page shows what is read: a check on a finished section, a
// count on a started chapter, and the chapter being read opened.
import { sectionsOf } from '../lib/book-nav.mjs';

export function markContents(course, state) {
	const lessons = new Map(sectionsOf(course).map((lesson) => [lesson.url, lesson]));
	const last = state.lastOpened?.key;
	for (const chapter of document.querySelectorAll('.contents-chapter, .stage-read')) {
		const links = [...chapter.querySelectorAll(chapter.matches('.stage-read') ? 'a' : 'li a, :is(h3, h4) > a')];
		let read = 0;
		for (const link of links) {
			const lesson = lessons.get(link.pathname);
			if (!lesson) continue;
			if (state.entries[lesson.key]?.read) {
				read++;
				link.dataset.read = '';
				link.setAttribute('aria-description', 'Read');
			}
			if (lesson.key === last && chapter.tagName === 'DETAILS') chapter.open = true;
		}
		const summary = chapter.querySelector('summary');
		if (!summary || !read) continue;
		const count = document.createElement('span');
		count.className = 'read-count';
		count.textContent = `${read} of ${links.length} read`;
		summary.append(count);
	}
}
