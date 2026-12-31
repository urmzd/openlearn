// The contents list, as HTML. The server renders it into the page and the
// reader renders it again when progress, headings or the active book change,
// so both sides share this one template.
import { icon } from './icons.mjs';
import { chaptersOf, duration, minutesOf, sectionTitle } from './book.mjs';

const escape = (text) => String(text).replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;').replace(/"/g, '&quot;');

function row({ url, title, note, mark, current, className = '', data = '' }) {
	const state = mark === 'read' ? `<span class="row-mark is-read">${icon('check')}<span class="sr-only">Read</span></span>` : '<span class="row-mark"></span>';
	return `<a class="row ${className}" href="${escape(url)}"${data}${current ? ` aria-current="${current}"` : ''}>${mark === undefined ? '' : state}<span class="row-title">${escape(title)}</span>${note ? `<span class="row-note">${escape(note)}</span>` : ''}</a>`;
}

// The headings of the section on screen, one step inside its row.
export const headingRows = ({ lesson, headings = [], heading = -1 }) => (headings.length
	? `<ol class="rows row-headings">${headings.map(({ id, title }, i) => `<li>${row({ url: `${lesson.url}#${id}`, title, data: ` data-heading="${i}"`, current: i === heading && 'location' })}</li>`).join('')}</ol>`
	: '');

// The sections of one chapter. The section on screen also lists its headings.
export function sectionRows({ chapter, lesson, headings = [], heading = -1, isRead = () => false }) {
	return `<ol class="rows">${chapter.map((item) => {
		const here = item === lesson;
		const inside = here ? headingRows({ lesson, headings, heading }) : '';
		return `<li>${row({ url: item.url, title: sectionTitle(item, chapter.length === 1), note: duration(item.minutes ?? 1), mark: isRead(item.key) ? 'read' : 'unread', data: ` data-key="${escape(item.key)}"`, current: here && 'page' })}${inside}</li>`;
	}).join('')}</ol>`;
}

// Every chapter of the book. `open` goes under the current chapter: its
// sections, or its headings when the chapter is one page and is itself the row.
export function chapterRows({ course, lesson, open = '', isRead = () => false }) {
	return `<ol class="rows">${chaptersOf(course).map((chapter) => {
		const here = chapter.id === lesson?.chapter;
		const read = chapter.sections.filter((item) => isRead(item.key)).length;
		const done = read === chapter.sections.length;
		const note = read && !done ? `${read} of ${chapter.sections.length}` : duration(minutesOf(chapter.sections));
		return `<li>${row({ url: chapter.url, title: chapter.title, note, mark: done ? 'read' : 'unread', className: 'row-chapter', current: here && (chapter.sections.length > 1 ? 'true' : 'page') })}${here ? open : ''}</li>`;
	}).join('')}</ol>`;
}

export const bookLinks = (course) => [
	course.glossary && `<a class="button" href="${escape(course.glossary)}">Glossary</a>`,
	course.pdf && `<a class="button" href="${escape(course.pdf)}">${icon('download')}Download PDF</a>`,
].filter(Boolean).join('');
