import { test } from 'node:test';
import assert from 'node:assert/strict';
import { chaptersOf, duration, findCourse, headingOf, placeOf, positionOf, readingOf, sectionTitle, sizeOf } from '../src/lib/book.mjs';
import { chapterRows, headingRows, sectionRows } from '../src/lib/contents.mjs';
import { readingMinutes } from '../src/lib/reading-time.mjs';
import fs from 'node:fs';
import { scrollIntent, WIDE } from '../src/scripts/chrome.mjs';
import { nextScale, SCALES } from '../src/lib/text-size.mjs';

const lesson = (key, chapter, title, minutes = 5) => ({ key, chapter, title, minutes, url: `/${key}/`, chapterTitle: `${chapter}. Chapter` });
const intro = lesson('intro', 1, 'Chapter 1: Languages');
const python = lesson('python', 1, '1.1 Python');
const types = lesson('types', 2, 'Chapter 2: Types', 70);
const course = { id: 'a', title: 'A', href: '/book/', glossary: '/book/glossary/', lessons: [{ key: 'book', url: '/book/', chapter: 0 }, intro, python, types] };

test('Next and Previous follow reading order across chapters and stop at the ends of the book', () => {
	const place = placeOf(course, '/python/');
	assert.deepEqual([place.prev, place.next, place.position, place.chapter.length], [intro, types, 2, 2]);
	assert.equal(placeOf(course, '/intro/').prev, undefined, 'the front page is not a section');
	assert.equal(placeOf(course, '/types/').next, undefined);
	assert.equal(placeOf(course, '/book/').lesson, undefined);
});

test('a book ends with its last chapter and keeps its references in the contents', () => {
	const sources = { ...lesson('sources', 3, 'Sources'), reference: true };
	const book = { ...course, lessons: [...course.lessons, sources] };
	assert.equal(placeOf(book, '/types/').next, undefined);
	assert.equal(placeOf(book, '/sources/').prev, types);
	assert.deepEqual(readingOf(book), [intro, python, types]);
	assert.equal(chaptersOf(book).at(-1).url, '/sources/');
});

test('a shared section stays in the book the reader is using', () => {
	const other = { id: 'b', title: 'B', href: '/other/', lessons: [python] };
	const library = { courses: [course, other] };
	assert.equal(findCourse(library, '/python/').id, 'a');
	assert.equal(findCourse(library, '/python/', 'b').id, 'b');
	assert.equal(findCourse(library, '/other/', 'a').id, 'b', 'a front page belongs to its own book');
	assert.equal(findCourse(library, '/book/glossary/').id, 'a');
	assert.equal(findCourse(library, '/overview/'), undefined);
});

test('the position counts sections, or chapters when a chapter is one page', () => {
	assert.deepEqual(positionOf(course, placeOf(course, '/python/')), { unit: 'Section', at: 2, of: 2 });
	assert.deepEqual(positionOf(course, placeOf(course, '/types/')), { unit: 'Chapter', at: 2, of: 2 });
	assert.deepEqual(chaptersOf(course).map((chapter) => chapter.url), ['/intro/', '/types/']);
	assert.equal(sectionTitle(intro), 'Introduction');
	assert.equal(sectionTitle(python), '1.1 Python');
});

test('the header names the chapter and section, or the book when a chapter is one page', () => {
	assert.deepEqual(headingOf(course, placeOf(course, '/intro/')), { over: '1. Chapter', title: 'Introduction' });
	assert.deepEqual(headingOf(course, placeOf(course, '/types/')), { over: 'A', title: '2. Chapter' });
	assert.equal(sizeOf(7, 120), '7 sections · 2 h');
	assert.equal(sizeOf(1, 3), '3 min', 'one page has no count');
});

test('contents rows mark what is read and where the reader is', () => {
	const place = placeOf(course, '/python/');
	const html = sectionRows({ ...place, headings: [{ id: 'lists', title: 'Lists <T>' }], heading: 0, isRead: (key) => key === 'intro' });
	assert.match(html, /href="\/intro\/"[^>]*><span class="row-mark is-read">/);
	assert.match(html, /href="\/python\/"[^>]* aria-current="page"><span class="row-mark"><\/span>/);
	assert.match(html, /href="\/python\/#lists" data-heading="0" aria-current="location"/);
	assert.match(html, /Lists &lt;T&gt;/);
	const all = chapterRows({ course, lesson: python, isRead: (key) => key === 'intro' });
	assert.match(all, /href="\/intro\/" aria-current="true".*1 of 2/);
	assert.match(all, /1 h/);
	const open = headingRows({ lesson: types, headings: [{ id: 'sets', title: 'Sets' }], heading: 0 });
	const single = chapterRows({ course, lesson: types, open });
	assert.equal(single.match(/href="\/types\/"/g).length, 1, 'a chapter of one page is listed once');
	assert.match(single, /href="\/types\/" aria-current="page".*href="\/types\/#sets"/);
});

test('reading time counts prose and code, and long times round to hours', () => {
	assert.equal(readingMinutes('One line.'), 1);
	assert.equal(readingMinutes('word '.repeat(660)), 3);
	assert.equal(readingMinutes(`---\ntitle: x\n---\n\`\`\`js\n${'call();\n'.repeat(60)}\`\`\`\n`), 2);
	assert.deepEqual([0, 59, 60, 100, 3000].map(duration), ['1 min', '59 min', '1 h', '1.5 h', '50 h']);
});

test('the bars hide while reading down and return on a deliberate scroll up', () => {
	let state = { hidden: false, anchor: 0 };
	const at = (y) => { state = scrollIntent({ y, ...state }); return state.hidden; };
	assert.equal(at(90), false, 'the top of a page always shows them');
	assert.equal(at(100), false);
	assert.equal(at(140), true);
	assert.equal(at(600), true);
	assert.equal(at(592), true, 'a small wobble does not bring them back');
	assert.equal(at(580), false);
	assert.equal(at(585), false);
	assert.equal(at(620), true);
	assert.equal(at(40), false);
});

test('text size moves one step at a time and stops at both ends', () => {
	assert.equal(nextScale(1, 1), 1.1);
	assert.equal(nextScale(1, -1), 0.92);
	assert.equal(nextScale(SCALES[0], -1), SCALES[0]);
	assert.equal(nextScale(SCALES.at(-1), 1), SCALES.at(-1));
});

test('the scripts and the styles agree on where the chapter list fits beside the text', () => {
	const css = fs.readFileSync(new URL('../src/styles/navigation.css', import.meta.url), 'utf8');
	assert.ok(css.includes(`@media ${WIDE} {`));
	assert.ok(css.includes(`@media ${WIDE.replace('>=', '<')} {`));
});
