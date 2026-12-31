import { test } from 'node:test';
import assert from 'node:assert/strict';
import { chapterLinks, sectionLinks } from '../src/scripts/contents.mjs';
import { adoptAssets } from '../src/lib/page-assets.mjs';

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

// A section added while reading must bring its code blocks' script with it.
function element(localName, given = {}) {
	const values = new Map(Object.entries(given));
	return {
		localName,
		removed: false,
		get attributes() { return [...values].map(([name, value]) => ({ name, value })); },
		getAttribute: (name) => values.get(name) ?? null,
		setAttribute: (name, value) => values.set(name, value),
		remove() { this.removed = true; },
	};
}

test('a section brings each stylesheet and script once, as new elements that run', () => {
	const head = [element('link', { rel: 'stylesheet', href: '/ec.css' })];
	const doc = { querySelectorAll: () => head, createElement: (name) => element(name), head: { append: (node) => head.push(node) } };
	const section = () => [element('link', { rel: 'stylesheet', href: '/ec.css' }), element('script', { type: 'module', src: '/ec.js' })];

	const first = section();
	adoptAssets({ querySelectorAll: () => first }, doc);
	assert.ok(first.every((node) => node.removed), 'none stays in the text');
	assert.deepEqual(head.map((node) => node.localName), ['link', 'script'], 'the stylesheet was already on the page');
	assert.notEqual(head[1], first[1], 'a parsed script never runs, so it is made again');
	assert.deepEqual(head[1].attributes, first[1].attributes);

	adoptAssets({ querySelectorAll: section }, doc);
	assert.equal(head.length, 2, 'the next section adds nothing');
});
