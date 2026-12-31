import { test } from 'node:test';
import assert from 'node:assert/strict';
import { answers, findSections, findTitles, marked, ownerOf } from '../src/lib/search.mjs';

const lesson = (url, title, chapter = 1) => ({ key: url, url, title, chapter, chapterTitle: title });
const ai = { id: 'ai', title: 'AI Engineering', description: 'Train, serve and govern models.', href: '/ai/', glossary: '/ai/glossary/', lessons: [lesson('/ai/', 'AI Engineering', 0), lesson('/ai/k/', '20.7 Deploying on Kubernetes'), lesson('/shared/', '1.2 Hash tables')] };
const code = { id: 'code', title: 'Programming', description: 'Choose algorithms.', href: '/code/', lessons: [lesson('/code/k/', 'Chapter 3: Kubernetes'), lesson('/shared/', '1.2 Hash tables'), lesson('/code/go/', '1.6 Go: packages')] };
const books = [ai, code];

test('a title matches by name first, then by what the book is about', () => {
	assert.deepEqual(findTitles(books, 'engin'), [ai]);
	assert.deepEqual(findTitles(books, 'algorithms'), [code]);
	assert.deepEqual(findTitles(books, 'models train'), [ai], 'the words can be in any order');
	assert.deepEqual(findTitles(books, ''), []);
});

test('a short word must be the whole word', () => {
	assert.deepEqual(findTitles(books, 'go'), [], '"go" is not "govern"');
	assert.deepEqual(findSections(books, 'go').map(({ lesson }) => lesson.url), ['/code/go/']);
});

test('a section named after the query comes first, and a shared section comes once', () => {
	assert.deepEqual(findSections(books, 'kubernetes').map(({ lesson }) => lesson.url), ['/code/k/', '/ai/k/']);
	assert.equal(findSections(books, 'hash table').length, 1);
	assert.ok(!findSections(books, 'engineering').length, 'a front page is a title, not a section');
});

test('a short word inside a phrase is a whole word, and the last word can be half typed', () => {
	assert.deepEqual(marked('Perplexity, bits per byte', 'bits per byt').filter(([, hit]) => hit).map(([piece]) => piece), ['bits', 'per', 'byte']);
});

test('a passage answers the query, or shares its stem, and a stray letter does not', () => {
	assert.ok(answers(['engine.'], 'engineering'));
	assert.ok(answers(['Kubernetes:'], 'kubernetes'));
	assert.ok(answers(['go'], 'go'));
	assert.ok(!answers(['z∈Z.'], 'zzzqq'));
});

test('accents and case do not matter, and the marks follow the words', () => {
	assert.equal(findTitles([{ ...ai, title: 'Café' }], 'CAFE').length, 1);
	assert.deepEqual(marked('Deploying on Kubernetes', 'kube on'), [['Deploying', false], [' ', false], ['on', true], [' ', false], ['Kubernetes', true]]);
});

test('a page knows its book, and the book being read wins', () => {
	assert.equal(ownerOf(books, '/shared/').course, ai);
	assert.equal(ownerOf(books, '/shared/', 'code').course, code);
	assert.equal(ownerOf(books, '/ai/glossary/').course, ai);
	assert.deepEqual(ownerOf(books, '/elsewhere/'), { course: undefined, lesson: undefined });
});
