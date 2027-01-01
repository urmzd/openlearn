// The reader's interface rules, from AGENTS.md. Each test fails when a pattern
// that was corrected comes back.
import { test } from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { follow } from '../src/scripts/bars.mjs';
import { canFollow } from '../src/scripts/restyle.mjs';
import rehypeCodeJoints, { joints } from '../src/lib/rehype-code-joints.mjs';
import { isEntries } from '../src/lib/rehype-entries.mjs';
import { SIZES, nearestSize } from '../src/lib/text-size.mjs';

const SRC = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '../src');
const files = ['components', 'scripts', 'styles', 'lib'].flatMap((dir) => fs.readdirSync(path.join(SRC, dir)).map((name) => path.join(SRC, dir, name)));
const read = (name) => fs.readFileSync(path.join(SRC, name), 'utf8');

test('no chevrons: an eye shows and hides, and an arrow has a shaft', () => {
	const chevron = /m6 9 6 6 6-6|m9 18 6-6-6-6|m15 18-6-6 6-6|m18 15-6-6-6 6|(?:right|left|up|down)-caret|[▸▾▶›»]/;
	for (const file of files) assert.doesNotMatch(fs.readFileSync(file, 'utf8'), chevron, path.relative(SRC, file));
});

test('Previous comes first and Next last, in the bar and at the end of a page', () => {
	const steps = read('components/Steps.astro');
	assert.ok(steps.indexOf('data-step="prev"') < steps.indexOf('<slot />') && steps.indexOf('<slot />') < steps.indexOf('data-step="next"'));
	const end = read('components/Pagination.astro');
	assert.ok(end.indexOf('data-end="prev"') < end.indexOf('data-end="next"'));
	const bars = read('styles/bars.css');
	assert.match(bars, /\.page-next \{[^}]*justify-content: flex-end;[^}]*margin-inline-start: auto;[^}]*text-align: end;/s, 'Next ends at the right edge');
	assert.match(bars, /\.reader-bar \[data-step='next'\] \{ margin-inline-start: auto; \}/, 'Next stays right when there is no Previous');
});

const walk = (from, ...stops) => stops.reduce((state, y) => follow(state, y), { y: from, turn: from, down: false, shown: true });

test('the controls leave on the way down and stay away while a reader goes back a few lines', () => {
	assert.equal(walk(200, 206).shown, true, 'a small move down keeps them');
	assert.equal(walk(200, 206, 214).shown, false);
	assert.equal(walk(200, 900, 780).shown, false, 'reading a few lines again is not a request for controls');
	assert.equal(walk(200, 900, 780, 730).shown, true, 'a long move up is');
	assert.equal(walk(200, 900, 900).shown, false, 'no movement changes nothing');
});

test('the page is the text: no frames, chips, lines or progress strip on it', () => {
	const reader = read('styles/reader.css');
	assert.match(reader, /:not\(pre\) > code \{ padding: 0; background: none; \}/, 'code in a sentence has no chip');
	assert.match(reader, /\.previews \.sl-markdown-content details\.concepts \{ display: none; \}/, 'a tap on a term replaces the list of concepts');
	assert.doesNotMatch(reader, /level-h2[^{]*\{[^}]*border-top/, 'white space opens a section');
	for (const file of files) assert.doesNotMatch(fs.readFileSync(file, 'utf8'), /reading-progress/, path.relative(SRC, file));
	const bars = read('styles/bars.css');
	assert.match(bars, /\.reader-bar \.control \{[^}]*border: 0; background: none;/, 'the bar has no boxes');
	assert.match(bars, /\.js:not\(\.controls\) \.reader-bar/, 'the bar waits for a tap');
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

test('a book cover and a covered practice answer do not share a class', () => {
	assert.match(read('styles/languages.css'), /^\.cover \{/m, 'the practice answer keeps .cover');
	assert.doesNotMatch(read('styles/custom.css'), /(?<![\w-])\.cover(?![\w-])/, 'a book uses .book-cover');
});

test('one paper and one frame: a book does not change the colours, and nothing stands beside the text', () => {
	const site = read('styles/custom.css');
	for (const name of ['paper', 'ink', 'muted', 'rule', 'card']) {
		assert.equal(site.match(new RegExp(`--book-${name}: `, 'g')).length, 2, `--book-${name} is set once for light and once for dark`);
		assert.doesNotMatch(read('styles/reader.css'), new RegExp(`--book-${name}:`), `a book page does not set its own --book-${name}`);
	}
	const [light, dark] = read('components/Head.astro').match(/light: '(#\w+)', dark: '(#\w+)'/).slice(1);
	assert.ok(site.includes(`--book-paper: ${light};`) && site.includes(`--book-paper: ${dark};`), "the browser's bars match the page");
	assert.match(read('styles/bars.css'), /\.sidebar \{ display: none; \}/);
	for (const file of files) assert.doesNotMatch(fs.readFileSync(file, 'utf8'), /chapter-rail|hide-rail|reading-location|book-context/, path.relative(SRC, file));
});

test('only a table or formula that scrolls gets a shade', () => {
	const site = read('styles/custom.css');
	assert.match(site, /:is\(table, \.katex-display\)\[tabindex\] \{\n\s*background:/);
	assert.equal(site.match(/var\(--book-shade\)/g).length, 2);
});

test('a cover picture fills its cover', () => {
	assert.match(read('styles/custom.css'), /\.sl-markdown-content \.book-cover img \{ position: absolute; inset: 0; margin: 0;/, "Starlight's space above a picture would leave a band");
});

test('a new text size shows on the screen first, and only text far from it follows', () => {
	const box = (top, height = 200) => ({ top, height, bottom: top + height });
	const waits = (holds) => [-900, -250, 0, 700, 900, 1200].map((top) => canFollow(box(top), 800, holds));
	assert.deepEqual(waits(true), [true, false, false, false, false, true]);
	assert.deepEqual(waits(false), [false, false, false, false, false, true], 'above the reader it would move the words, unless the browser holds the place');
	assert.equal(canFollow(box(5000, 0), 800, true), false, 'a hidden block has no height to hold');
});

test('code in a table breaks only where its parts meet', () => {
	const show = (text) => joints(text).map((part) => part ?? '|').join('');
	assert.equal(show('processor_config.json'), 'processor_|config.|json');
	assert.equal(show('go test ./internal/store'), 'go test ./internal/|store');
	for (const whole of ['math.pi', 'float[2]', '1234567.891', '0.0000001e-5', '__init__']) assert.equal(show(whole), whole);

	const code = (value) => ({ type: 'element', tagName: 'code', children: [{ type: 'text', value }] });
	const cell = { type: 'element', tagName: 'td', children: [code('attention_mask')] };
	const line = { type: 'element', tagName: 'p', children: [code('attention_mask')] };
	rehypeCodeJoints()({ type: 'root', children: [cell, line] });
	assert.deepEqual(cell.children[0].children.map((child) => child.value ?? child.tagName), ['attention_', 'wbr', 'mask']);
	assert.equal(line.children[0].children.length, 1, 'code in a line of text is left alone');

	const words = { type: 'element', tagName: 'td', children: [{ type: 'text', value: 'Decouple producers/consumers, I/O and 10/12/2026' }] };
	const formula = { type: 'element', tagName: 'td', children: [{ type: 'element', tagName: 'span', properties: { className: ['katex'] }, children: [{ type: 'text', value: 'distance/duration' }] }] };
	rehypeCodeJoints()({ type: 'root', children: [words, formula] });
	assert.deepEqual(words.children.map((child) => child.value ?? child.tagName), ['Decouple producers/', 'wbr', 'consumers, I/O and 10/12/2026']);
	assert.equal(formula.children[0].children.length, 1, 'a formula is left to KaTeX');
	assert.match(read('styles/custom.css'), /:is\(td, th\) code \{ overflow-wrap: break-word; \}/);
});

test('a wide table of sentences is a list of entries on a phone, and a table of values is not', () => {
	const el = (tagName, children, properties = {}) => ({ type: 'element', tagName, properties, children });
	const table = (head, ...rows) => el('table', [
		el('thead', [el('tr', head.map((text) => el('th', [{ type: 'text', value: text }])))]),
		el('tbody', rows.map((row) => el('tr', row.map((text) => el('td', [{ type: 'text', value: text }]))))),
	]);
	const words = ['Best quality', 'AWQ or GPTQ with the Marlin kernel', '4 bits, 16 for activations', 'Keeps the salient channels'];
	assert.equal(isEntries(table(['Goal', 'Use', 'Bits', 'Why'], words)), true);
	assert.equal(isEntries(table(['n', 'Time', 'Memory', 'Cost'], ['1', '20 ms', '4 GB', '$1'])), false, 'values are for scanning');
	assert.equal(isEntries(table(['Term', 'Meaning'], ['Batch', 'The examples that one step uses'])), false, 'two columns fit');
	assert.equal(isEntries(table(['Mistake', 'Symptom', 'Fix'], ['No mask', 'The loss falls far too quickly in training', 'Apply the causal mask before the softmax'])), true);
	assert.equal(isEntries(table(['Symbol', 'Meaning', 'Type'], ['d', 'width of the model', 'an integer'])), false, 'three short columns fit');
	assert.equal(isEntries(table(['Technique', 'Where it appears', 'Why it matters'], ['Backpropagation', 'recommendation systems', 'one training algorithm'])), true, 'long words hold three columns open');
	assert.equal(isEntries(table(['Goal', '', 'Bits', 'Why'], words)), false, 'a cell needs the name of its column');
	assert.equal(isEntries({ ...table(['English', 'Spanish', 'Sound', 'Notes'], words), properties: { className: ['phrases'] } }), false, 'a phrase has its own form');
	const styles = read('styles/reader.css');
	assert.match(styles, /table\.entries td \+ td::before \{ content: attr\(data-label\)/, 'the name shows beside the value');
});

test('a short control still takes a tap on 44 pixels', () => {
	const styles = read('styles/custom.css');
	assert.match(styles, /\.shelf-browse button::before \{ content: ''; position: absolute; inset: 0 -\.75rem; \}/, '"All" is 20 pixels wide');
	assert.match(styles, /\.site-title \{[^}]*min-height: 2\.75rem/);
	assert.match(styles, /\.concept-source a \{[^}]*padding-block: \.75rem/);
});
