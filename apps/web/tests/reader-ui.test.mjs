// The reader's interface rules, from AGENTS.md. Each test fails when a pattern
// that was corrected comes back.
import { test } from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { follow } from '../src/scripts/bars.mjs';
import { SIZES, nearestSize } from '../src/lib/text-size.mjs';

const SRC = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '../src');
const files = ['components', 'scripts', 'styles', 'lib'].flatMap((dir) => fs.readdirSync(path.join(SRC, dir)).map((name) => path.join(SRC, dir, name)));
const read = (name) => fs.readFileSync(path.join(SRC, name), 'utf8');

test('no chevrons: an eye shows and hides, and an arrow has a shaft', () => {
	const chevron = /m6 9 6 6 6-6|m9 18 6-6-6-6|m15 18-6-6 6-6|m18 15-6-6-6 6|(?:right|left|up|down)-caret|[▸▾▶›»]/;
	for (const file of files) assert.doesNotMatch(fs.readFileSync(file, 'utf8'), chevron, path.relative(SRC, file));
	assert.match(read('styles/custom.css'), /#starlight__sidebar \.caret \{ display: none; \}/, "Starlight's own caret is hidden");
});

test('Previous comes first and Next last, in the bar and at the end of a page', () => {
	const steps = read('components/Steps.astro');
	assert.ok(steps.indexOf('data-step="prev"') < steps.indexOf('<slot />') && steps.indexOf('<slot />') < steps.indexOf('data-step="next"'));
	const end = read('components/Pagination.astro');
	assert.ok(end.indexOf('data-end="prev"') < end.indexOf('data-end="next"'));
	const bars = read('styles/bars.css');
	assert.match(bars, /\.page-next \{[^}]*justify-content: flex-end;[^}]*text-align: end;/s, 'Next ends at the right edge');
	assert.match(bars, /\.reader-bar \[data-step='next'\] \{ margin-inline-start: auto; \}/, 'Next stays right when there is no Previous');
});

const walk = (from, ...stops) => stops.reduce((state, y) => follow(state, y), { y: from, turn: from, down: false, away: false });

test('the bars leave on the way down and return on a deliberate move up', () => {
	assert.equal(walk(200, 206).away, false, 'a small move down keeps them');
	assert.equal(walk(200, 206, 214).away, true);
	assert.equal(walk(200, 400, 390).away, true, 'a resting thumb does not bring them back');
	assert.equal(walk(200, 400, 390, 370).away, false);
	assert.equal(walk(200, 400, 40).away, false, 'the top of the page always has them');
	assert.equal(walk(200, 400, 400).away, true, 'no movement changes nothing');
});

test('a saved text size maps to a step, and the normal size is one', () => {
	assert.ok(SIZES.includes(1));
	assert.equal(SIZES[nearestSize(1)], 1);
	assert.equal(SIZES[nearestSize(1.21)], 1.2);
	assert.equal(SIZES[nearestSize(9)], SIZES.at(-1));
	assert.deepEqual([...SIZES].sort((a, b) => a - b), SIZES);
	const head = read('components/Head.astro');
	assert.ok(head.includes(`size >= ${SIZES[0]} && size <= ${SIZES.at(-1)}`), 'Head.astro accepts every step');
	assert.ok(head.includes("'openlearn-text-size'"), 'Head.astro reads the saved size');
});
