import { test } from 'node:test';
import assert from 'node:assert/strict';
import { chapterLinks, sectionLinks } from '../src/scripts/contents.mjs';

const first = { chapter: 1, url: '/intro/', title: 'Chapter 1: Languages' };
const second = { chapter: 1, url: '/python/', title: '1.1 Python' };
const next = { chapter: 2, url: '/types/', title: 'Chapter 2: Types' };

test('chapter navigation skips the front page and keeps the first link per chapter in reading order', () => {
	const course = { href: '/book/', lessons: [{ url: '/book/' }, first, second, next] };
	assert.deepEqual(chapterLinks(course), [first, next]);
});

test('headings follow the current lesson and link to its own URL after continuous scrolling', () => {
	const chapter = [first, second];
	const headings = [{ id: 'examples', textContent: ' Examples ' }];
	const initial = sectionLinks(chapter, first, headings);
	assert.deepEqual(initial.map((link) => link.title), ['Overview', 'Examples', '1.1 Python']);
	assert.equal(initial[1].url, '/intro/#examples');
	const after = sectionLinks(chapter, second, headings);
	assert.deepEqual(after.map((link) => link.url), ['/intro/', '/python/', '/python/#examples']);
	assert.equal(after[2].heading, headings[0]);
});
