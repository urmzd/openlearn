// Where a page sits in its book: the book, the section, and the steps either
// side of it. The pages render these links, and the reader keeps them current
// while a chapter scrolls, so both use the same rules.

// A book's sections in reading order. Its front page is not a section.
export const sectionsOf = (course) => course.lessons.filter((lesson) => lesson.url !== course.href);

// A section can belong to more than one book. The book being read wins.
export function findPlace(courses, path, activeId) {
	const holds = (course) => sectionsOf(course).some((lesson) => lesson.url === path);
	const course = courses.find((item) => item.href === path || item.glossary === path)
		?? courses.find((item) => item.id === activeId && holds(item))
		?? courses.find(holds);
	return { course, lesson: course && sectionsOf(course).find((lesson) => lesson.url === path) };
}

// Back from a section or a glossary is its book. Back from a book is the shelf.
export function parentOf(course, path) {
	return course && course.href !== path
		? { url: course.href, title: course.title }
		: { url: '/', title: 'Library' };
}

export function stepsFrom(course, lesson) {
	const sections = sectionsOf(course);
	const index = lesson ? sections.indexOf(lesson) : -1;
	const before = sections[index - 1];
	const after = sections[index + 1];
	const opens = after && after.chapter !== lesson?.chapter;
	return {
		prev: before ? { url: before.url, label: 'Previous', title: before.title }
			: lesson && { url: course.href, label: 'Contents', title: course.title },
		next: after && { url: after.url, label: opens ? 'Next chapter' : 'Next section', title: opens ? after.chapterTitle : after.title },
	};
}

// What the reading bar says. "2 of 7" counts the sections of a chapter. When a
// chapter is one section, as in a language guide, it counts the book's chapters.
export function placeOf(course, lesson) {
	const chapter = sectionsOf(course).filter((item) => item.chapter === lesson.chapter);
	if (chapter.length > 1) {
		return { title: overview(lesson) ?? lesson.title, count: `${chapter.indexOf(lesson) + 1} of ${chapter.length}` };
	}
	const chapters = [...new Set(sectionsOf(course).map((item) => item.chapter))];
	return { title: lesson.chapterTitle, count: `${chapters.indexOf(lesson.chapter) + 1} of ${chapters.length}` };
}

// A chapter's opening section repeats the chapter's name, so lists call it Overview.
export const overview = (lesson) => (lesson.title.startsWith('Chapter ') ? 'Overview' : undefined);

// A numbered title reads as a small label over the name, as a book sets it.
export function splitTitle(title) {
	const [, label, name] = title.match(/^(Chapter \d+|Appendix [A-Z]+|[A-Z\d]+\.\d+):?\s+(.+)$/) ?? [];
	return label ? { label, name, join: /^(Chapter|Appendix)/.test(label) ? ': ' : ' ' } : { name: title };
}
