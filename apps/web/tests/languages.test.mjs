import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import test from 'node:test';
import { fileURLToPath } from 'node:url';
import { chapterSlug, chapterTitle, parsePath, parseReadme } from '../scripts/languages.mjs';
import { cellKind, splitRoman, splitRuns } from '../src/lib/rehype-languide.mjs';

const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '../../../packs/languide');
const slugs = fs.readdirSync(path.join(ROOT, 'languages')).filter((slug) => fs.existsSync(path.join(ROOT, 'languages', slug, 'guide.json')));
const guide = (slug) => JSON.parse(fs.readFileSync(path.join(ROOT, 'languages', slug, 'guide.json'), 'utf8'));

test('a chapter file gives one route and one title', () => {
	assert.equal(chapterSlug('05-directions-navigation.md'), 'directions-navigation');
	assert.equal(chapterTitle('05-directions-navigation.md'), 'Directions');
	assert.equal(chapterTitle('00-cover.md'), 'About this guide');
	assert.equal(chapterTitle('12-small-talk.md'), 'Small talk');
});

test('path.tsv rows become stages and comment lines are skipped', () => {
	const stages = parsePath('# stage\ttitle\tfiles\tdone when\tcheck\n1\tCore phrases\ta.md, b.md\tYou can greet.\t-\n');
	assert.deepEqual(stages, [{ stage: 1, title: 'Core phrases', files: ['a.md', 'b.md'], done: 'You can greet.' }]);
});

test('the path README splits into a lead, the rest and the session routine', () => {
	const readme = parseReadme('# Japanese\n\nLead.\n\n**For**: A traveler.\n\nStages are in [`path.tsv`](path.tsv).\n\n## A 30-minute session\n\nRoutine.\n');
	assert.equal(readme.lead, 'Lead.');
	assert.equal(readme.rest, '**For**: A traveler.\n\nStages are listed below.');
	assert.equal(readme.after, '## A 30-minute session\n\nRoutine.');
});

test('target-script text is split into runs with a language', () => {
	assert.deepEqual(splitRuns('Exit 出口 (deguchi)', { cjk: 'ja' }), [{ text: 'Exit ' }, { text: '出口', lang: 'ja', rtl: false }, { text: ' (deguchi)' }]);
	assert.deepEqual(splitRuns('ممنوع التدخين: no smoking', { arabic: 'ar' }), [{ text: 'ممنوع التدخين', lang: 'ar', rtl: true }, { text: ': no smoking' }]);
	assert.deepEqual(splitRuns('падар پدر', { cyrillic: 'tg', arabic: 'fa' }).map((part) => part.lang), ['tg', undefined, 'fa']);
	assert.deepEqual(splitRuns('Entrée', {}), [{ text: 'Entrée' }]);
});

test('a romanized word is kept whole', () => {
	assert.deepEqual(splitRoman('Say nǐ hǎo ma.'), [{ text: 'Say ' }, { text: 'nǐ', roman: true }, { text: ' ' }, { text: 'hǎo', roman: true }, { text: ' ma.' }]);
	assert.deepEqual(splitRoman('(mamnūʿ at-tadkhīn)'), [{ text: '(' }, { text: 'mamnūʿ', roman: true }, { text: ' ' }, { text: 'at-tadkhīn', roman: true }, { text: ')' }]);
	assert.deepEqual(splitRoman('Entrée'), [{ text: 'Entrée' }]);
});

test('every path names chapters that exist', () => {
	for (const slug of slugs) {
		for (const stage of parsePath(fs.readFileSync(path.join(ROOT, 'paths', slug, 'path.tsv'), 'utf8'))) {
			for (const file of stage.files) assert.ok(fs.existsSync(path.join(ROOT, file)), `paths/${slug}/path.tsv stage ${stage.stage}: ${file}`);
		}
	}
});

test('every figure has a light and a dark file and a chapter that shows it', () => {
	for (const slug of slugs) {
		const dir = path.join(ROOT, 'languages', slug, 'figures');
		if (!fs.existsSync(dir)) continue;
		const chapters = fs.readdirSync(path.join(ROOT, 'languages', slug, 'chapters')).map((file) => fs.readFileSync(path.join(ROOT, 'languages', slug, 'chapters', file), 'utf8')).join('\n');
		for (const figure of JSON.parse(fs.readFileSync(path.join(dir, 'figures.json'), 'utf8'))) {
			assert.ok(fs.existsSync(path.join(dir, `${figure.name}.svg`)), `${slug}/${figure.name}.svg`);
			assert.ok(fs.existsSync(path.join(dir, `${figure.name}-dark.svg`)), `${slug}/${figure.name}-dark.svg`);
			assert.match(chapters, new RegExp(`\\]\\(\\.\\./figures/${figure.name}\\.svg\\)`), `${slug}: no chapter shows ${figure.name}.svg`);
		}
	}
});

test('the README language table matches each guide.json', () => {
	const readme = fs.readFileSync(path.join(ROOT, 'README.md'), 'utf8');
	for (const slug of slugs) {
		const { title, script, varieties } = guide(slug);
		assert.ok(readme.includes(`| ${title} | ${script} | ${varieties} |`), `README.md has no row for ${title} that matches languages/${slug}/guide.json`);
	}
});

test('a phrase table names what each cell is', () => {
	const spanish = ['English', 'Spanish', 'Pronunciation', 'Notes'];
	assert.deepEqual(spanish.map((_, i) => cellKind(spanish, i)), ['means', 'says', 'sounds', 'note']);
	const japanese = ['Politeness', 'Japanese', 'Romaji', 'Tokyo', 'Osaka', 'Kyoto', 'Usage'];
	assert.deepEqual(japanese.map((_, i) => cellKind(japanese, i)), ['means', 'says', 'sounds', 'also', 'also', 'also', 'note']);
});
