// One pass over each chapter's HTML:
//   1. Text in the target script gets a lang attribute (and dir for Arabic
//      script), so screen readers switch voice and CSS can size the script.
//   2. Where the brand face lacks letters of the romanization (pinyin, Arabic
//      transliteration), each romanized word gets class="roman" and is set
//      whole in Noto Sans. A word never mixes two faces.
//   3. Tables under a "Practice" heading get class="practice".
//   4. A phrase table names each cell, so a phone can set a row as an entry.
//   5. A figure that has a dark variant is emitted twice, one for each theme.
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const GENERATED = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '../generated');
const read = (name) => JSON.parse(fs.readFileSync(path.join(GENERATED, name), 'utf8'));

const SCRIPTS = {
	cjk: '\\u3040-\\u30ff\\u3400-\\u4dbf\\u4e00-\\u9fff\\uff00-\\uffef\\u3000-\\u303f',
	arabic: '\\u0600-\\u06ff\\u0750-\\u077f\\u08a0-\\u08ff\\ufb50-\\ufdff\\ufe70-\\ufefc',
	cyrillic: '\\u0400-\\u052f',
};

// A run starts and ends on a letter of the script. Spaces, digits and
// punctuation inside it belong to it.
const runPattern = (script) => new RegExp(`[${SCRIPTS[script]}](?:[\\s\\d\\p{P}]*[${SCRIPTS[script]}])*`, 'gu');

export function splitRuns(text, scripts) {
	let parts = [{ text }];
	for (const [script, lang] of Object.entries(scripts)) {
		const pattern = runPattern(script);
		parts = parts.flatMap((part) => {
			if (part.lang) return [part];
			const out = [];
			let last = 0;
			for (const match of part.text.matchAll(pattern)) {
				if (match.index > last) out.push({ text: part.text.slice(last, match.index) });
				out.push({ text: match[0], lang, rtl: script === 'arabic' });
				last = match.index + match[0].length;
			}
			if (last < part.text.length) out.push({ text: part.text.slice(last) });
			return out;
		});
	}
	return parts;
}

const textOf = (node) => (node.type === 'text' ? node.value : (node.children ?? []).map(textOf).join(''));
const SKIP = new Set(['pre', 'code', 'script', 'style', 'svg']);

function tagScripts(node, scripts) {
	if (!node.children || SKIP.has(node.tagName)) return;
	node.children = node.children.flatMap((child) => {
		if (child.type !== 'text') {
			tagScripts(child, scripts);
			return [child];
		}
		const parts = splitRuns(child.value, scripts);
		if (parts.length === 1 && !parts[0].lang) return [child];
		return parts.map((part) => part.lang
			? { type: 'element', tagName: 'span', properties: { lang: part.lang, ...(part.rtl ? { dir: 'rtl' } : {}) }, children: [{ type: 'text', value: part.text }] }
			: { type: 'text', value: part.text });
	});
}

// Letters past Latin-1: long vowels, tone marks, dotted consonants, ʿ and ʾ.
const EXTENDED = '\\u0100-\\u024f\\u02b0-\\u02ff\\u1e00-\\u1eff';
const ROMAN_WORD = new RegExp(`[\\p{L}\\p{M}'’-]*[${EXTENDED}][\\p{L}\\p{M}'’-]*`, 'gu');
const ROMAN_COLUMN = /^(pinyin|transliteration)$/i;
const hasClass = (node, name) => (node.properties?.className ?? []).includes(name);
const addClass = (node, name) => { node.properties = { ...node.properties, className: [...(node.properties?.className ?? []), name] }; };
const elements = (node, tagName) => (node.children ?? []).filter((child) => child.type === 'element' && child.tagName === tagName);

export function splitRoman(text) {
	const out = [];
	let last = 0;
	for (const match of text.matchAll(ROMAN_WORD)) {
		if (match.index > last) out.push({ text: text.slice(last, match.index) });
		out.push({ text: match[0], roman: true });
		last = match.index + match[0].length;
	}
	if (last < text.length) out.push({ text: text.slice(last) });
	return out;
}

function tagRoman(node) {
	if (!node.children || SKIP.has(node.tagName) || hasClass(node, 'roman')) return;
	if (node.tagName === 'table') {
		const head = elements(elements(node, 'thead')[0] ?? {}, 'tr')[0];
		const columns = elements(head ?? {}, 'th').map((cell) => ROMAN_COLUMN.test(textOf(cell).trim()));
		for (const body of elements(node, 'tbody')) for (const row of elements(body, 'tr')) {
			elements(row, 'td').forEach((cell, index) => { if (columns[index]) addClass(cell, 'roman'); });
		}
	}
	node.children = node.children.flatMap((child) => {
		if (child.type !== 'text') {
			tagRoman(child);
			return [child];
		}
		const parts = splitRoman(child.value);
		if (!parts.some((part) => part.roman)) return [child];
		return parts.map((part) => part.roman
			? { type: 'element', tagName: 'span', properties: { className: ['roman'] }, children: [{ type: 'text', value: part.text }] }
			: { type: 'text', value: part.text });
	});
}

function markPractice(tree) {
	let practice = false;
	for (const node of tree.children) {
		if (node.type !== 'element') continue;
		if (node.tagName === 'h2') practice = textOf(node).trim().toLowerCase() === 'practice';
		else if (practice && node.tagName === 'table') {
			node.properties = { ...node.properties, className: [...(node.properties?.className ?? []), 'practice'] };
		}
	}
}

// "English | Spanish | Pronunciation | Notes" is a phrasebook. The first cell is
// what you mean, the second is what you say, and a note closes the entry.
const SOUND = /^(romaji|pinyin|transliteration|pronunciation)$/i;
export function cellKind(headings, index) {
	if (index === 0) return 'means';
	if (index === 1) return 'says';
	if (SOUND.test(headings[index])) return 'sounds';
	return index === headings.length - 1 ? 'note' : 'also';
}
const rowsOf = (node, name) => (node.children ?? []).flatMap((child) => (child.type !== 'element' ? [] : child.tagName === name ? [child] : rowsOf(child, name)));

function markPhrases(tree) {
	for (const table of rowsOf(tree, 'table')) {
		const headings = rowsOf(table, 'th').map((cell) => textOf(cell).trim());
		if (headings.length < 4 || !/^(english|pattern|politeness|phrase)$/i.test(headings[0])) continue;
		table.properties = { ...table.properties, className: [...(table.properties?.className ?? []), 'phrases'] };
		for (const row of rowsOf(table, 'tr')) {
			rowsOf(row, 'td').forEach((cell, index) => {
				cell.properties = { ...cell.properties, className: [cellKind(headings, index)], 'data-label': headings[index] };
			});
		}
	}
}

function themeFigures(node, figures) {
	if (!node.children) return;
	node.children = node.children.flatMap((child) => {
		if (child.type !== 'element') return [child];
		const figure = child.tagName === 'img' ? figures[child.properties?.src] : null;
		if (!figure) {
			themeFigures(child, figures);
			return [child];
		}
		const base = { ...child.properties, width: figure.width, height: figure.height, loading: 'lazy', decoding: 'async' };
		const light = { ...child, properties: { ...base, className: ['figure', ...(figure.dark ? ['figure-light'] : [])] } };
		if (!figure.dark) return [light];
		return [light, { ...child, properties: { ...base, src: figure.dark, className: ['figure', 'figure-dark'] } }];
	});
}

export default function rehypeLanguide() {
	const { guides, figures } = read('languages.json');
	return (tree, file) => {
		const [section, slug] = path.relative(path.resolve('src/content/docs'), file.path ?? '').split(path.sep);
		if (section !== 'languages') return;
		const guide = guides.find((entry) => entry.slug === slug);
		if (!guide) return;
		tagScripts(tree, guide.scripts);
		if (guide.romanization === 'noto') tagRoman(tree);
		markPractice(tree);
		markPhrases(tree);
		themeFigures(tree, figures);
	};
}
