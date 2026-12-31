// Where a page sits in its book. The server renders navigation from this, and
// the reader uses the same functions when a section is loaded while scrolling
// or when a shared section was reached through another book.

export function findCourse(library, pathname, preferred) {
	const holds = (course) => course.href === pathname || course.glossary === pathname
		|| course.lessons.some((lesson) => lesson.url === pathname);
	const owners = library.courses.filter(holds);
	return owners.find((course) => course.href === pathname || course.glossary === pathname)
		?? owners.find((course) => course.id === preferred)
		?? owners[0];
}

// Reading order without the book's own front page. References close the list:
// they are in the contents, but they are not part of the reading itself.
export const sectionsOf = (course) => course.lessons.filter((lesson) => lesson.url !== course.href);
export const readingOf = (course) => sectionsOf(course).filter((lesson) => !lesson.reference);

export function placeOf(course, pathname) {
	const sections = sectionsOf(course);
	const index = sections.findIndex((lesson) => lesson.url === pathname);
	const lesson = sections[index];
	if (!lesson) return { sections, chapter: [], position: 0 };
	const chapter = sections.filter((item) => item.chapter === lesson.chapter);
	const after = sections[index + 1];
	// A book ends with its last chapter, not in its list of references.
	const next = after?.reference && !lesson.reference ? undefined : after;
	return { sections, lesson, chapter, position: chapter.indexOf(lesson) + 1, prev: sections[index - 1], next };
}

// Chapters in reading order, each with its sections.
export function chaptersOf(course) {
	const chapters = [];
	for (const lesson of sectionsOf(course)) {
		if (chapters.at(-1)?.id !== lesson.chapter) chapters.push({ id: lesson.chapter, title: lesson.chapterTitle, url: lesson.url, sections: [] });
		chapters.at(-1).sections.push(lesson);
	}
	return chapters;
}

// A chapter's opening page repeats the chapter title, which is already on
// screen. A chapter of one page has no parts, so it keeps its own title.
export const sectionTitle = (lesson, alone = false) => (alone ? lesson.chapterTitle : /^(Chapter|Appendix) /.test(lesson.title) || lesson.title === lesson.chapterTitle ? 'Introduction' : lesson.title);

export const minutesOf = (lessons) => lessons.reduce((total, lesson) => total + (lesson.minutes ?? 0), 0);

export function duration(minutes) {
	if (minutes < 60) return `${Math.max(1, minutes)} min`;
	const hours = minutes / 60;
	return `${hours < 10 ? Math.round(hours * 2) / 2 : Math.round(hours)} h`;
}

// The two lines of the header: what holds this page, then the page itself.
export function headingOf(course, { lesson, chapter }) {
	const alone = chapter.length === 1;
	return { over: alone ? course.title : lesson.chapterTitle, title: sectionTitle(lesson, alone) };
}

// "7 sections · 2 h". One page is only a length of time.
export const sizeOf = (count, minutes) => (count > 1 ? `${count} sections · ${duration(minutes)}` : duration(minutes));

// "Section 2 of 7", or "Chapter 3 of 12" in a book whose chapters are one page.
export function positionOf(course, place) {
	if (place.chapter.length > 1) return { unit: 'Section', at: place.position, of: place.chapter.length };
	const chapters = chaptersOf(course);
	return { unit: 'Chapter', at: chapters.findIndex((chapter) => chapter.id === place.lesson.chapter) + 1, of: chapters.length };
}
