import { test } from 'node:test';
import assert from 'node:assert/strict';
import { findPlace, parentOf, placeOf, sectionsOf, splitTitle, stepsFrom } from '../src/lib/book-nav.mjs';

const front = { key: 'front', chapter: 0, chapterTitle: 'Start here', url: '/book/', title: 'Book' };
const intro = { key: 'intro', chapter: 1, chapterTitle: '1. Languages', url: '/one/', title: 'Chapter 1: Languages' };
const python = { key: 'python', chapter: 1, chapterTitle: '1. Languages', url: '/one/python/', title: '1.1 Python' };
const types = { key: 'types', chapter: 2, chapterTitle: '2. Types', url: '/two/', title: 'Chapter 2: Types' };
const book = { id: 'book', title: 'Book', href: '/book/', glossary: '/book/glossary/', lessons: [front, intro, python, types] };
const other = { id: 'other', title: 'Other', href: '/other/', lessons: [types] };

test('a book front page is not one of its sections', () => {
	assert.deepEqual(sectionsOf(book), [intro, python, types]);
	assert.deepEqual(findPlace([book], '/book/'), { course: book, lesson: undefined });
	assert.deepEqual(findPlace([book], '/book/glossary/'), { course: book, lesson: undefined });
});

test('a shared section belongs to the book being read', () => {
	assert.equal(findPlace([book, other], '/two/').course, book);
	assert.equal(findPlace([book, other], '/two/', 'other').course, other);
	assert.equal(findPlace([book], '/elsewhere/').course, undefined);
});

test('Previous and Next follow reading order and name what they open', () => {
	assert.deepEqual(stepsFrom(book, intro).prev, { url: '/book/', label: 'Contents', title: 'Book' });
	assert.deepEqual(stepsFrom(book, intro).next, { url: '/one/python/', label: 'Next section', title: '1.1 Python' });
	assert.deepEqual(stepsFrom(book, python).next, { url: '/two/', label: 'Next chapter', title: '2. Types' });
	assert.deepEqual(stepsFrom(book, types).prev, { url: '/one/python/', label: 'Previous', title: '1.1 Python' });
	assert.equal(stepsFrom(book, types).next, undefined);
	assert.deepEqual(stepsFrom(book), { prev: undefined, next: { url: '/one/', label: 'Next chapter', title: '1. Languages' } });
});

test('the reading bar counts sections, or chapters when a chapter is one section', () => {
	assert.deepEqual(placeOf(book, intro), { title: 'Overview', count: '1 of 2' });
	assert.deepEqual(placeOf(book, python), { title: '1.1 Python', count: '2 of 2' });
	assert.deepEqual(placeOf(book, types), { title: '2. Types', count: '2 of 2' });
});

test('back goes up one level', () => {
	assert.deepEqual(parentOf(book, '/one/'), { url: '/book/', title: 'Book' });
	assert.deepEqual(parentOf(book, '/book/'), { url: '/', title: 'Library' });
	assert.deepEqual(parentOf(undefined, '/elsewhere/'), { url: '/', title: 'Library' });
});

test('a numbered title splits into a label and a name', () => {
	assert.deepEqual(splitTitle('Chapter 7: Tokenizers'), { label: 'Chapter 7', name: 'Tokenizers', join: ': ' });
	assert.deepEqual(splitTitle('7.2 Byte-level BPE'), { label: '7.2', name: 'Byte-level BPE', join: ' ' });
	assert.deepEqual(splitTitle('A.1 Sources'), { label: 'A.1', name: 'Sources', join: ' ' });
	assert.deepEqual(splitTitle('Appendix B: Sources'), { label: 'Appendix B', name: 'Sources', join: ': ' });
	assert.deepEqual(splitTitle('Writing system'), { name: 'Writing system' });
});
