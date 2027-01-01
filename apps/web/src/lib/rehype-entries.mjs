// A table of sentences does not fit a phone: it is cut at the edge, or its
// columns hold two words a line. Such a table gets class="entries" and a name on
// each cell, so a phone can set a row as an entry, like a phrase. A table of
// short values, such as numbers or letters, is for scanning and stays a table.
//
// The average length of a cell after the first decides. Three columns of short
// phrases often fit, so there the longest pieces that cannot break decide too.
// The limits were measured on a 390 pixel screen.
const PHRASE = 12;
const SENTENCE = 30;
const LETTERS = 36;

const classes = (node) => node.properties?.className ?? [];
const rowsOf = (node, name) => (node.children ?? []).flatMap((child) => (child.type !== 'element' ? [] : child.tagName === name ? [child] : rowsOf(child, name)));

// The text of a cell as it shows. KaTeX also holds the source of each formula.
function textOf(node) {
	if (node.type === 'text') return node.value;
	if (classes(node).includes('katex-mathml')) return '';
	return (node.children ?? []).map(textOf).join('');
}

// The letters in the longest piece of a cell that cannot break. This runs after
// rehype-code-joints.mjs, which marks where a long word can. KaTeX breaks a
// formula only between its bases.
function longestPiece(cell) {
	const pieces = [''];
	(function walk(node) {
		if (classes(node).includes('katex-mathml')) return;
		if (node.tagName === 'wbr') pieces.push('');
		else if (classes(node).includes('base')) pieces.push(textOf(node).replaceAll('\u200b', ''), '');
		else if (node.type === 'text') node.value.split(/\s+|(?<=-)/).forEach((text, index) => pieces.push(index ? text : pieces.pop() + text));
		else (node.children ?? []).forEach(walk);
	})(cell);
	return Math.max(...pieces.map((piece) => piece.length));
}

export function isEntries(table) {
	const head = rowsOf(table, 'th');
	const body = rowsOf(table, 'tr').map((row) => rowsOf(row, 'td')).filter((row) => row.length);
	if (head.length < 3 || !body.length || classes(table).some((name) => name === 'phrases' || name === 'practice')) return false;
	if (body.some((row) => row.length !== head.length)) return false;
	// A name must work as plain text beside its value.
	if (head.slice(1).some((cell) => !textOf(cell).trim() || rowsOf(cell, 'span').some((span) => classes(span).includes('katex')))) return false;
	const values = body.flatMap((row) => row.slice(1)).map((cell) => textOf(cell).trim().length);
	const mean = values.reduce((sum, length) => sum + length, 0) / values.length;
	if (mean < PHRASE || head.length > 3 || mean >= SENTENCE) return mean >= PHRASE;
	return head.reduce((sum, cell, index) => sum + Math.max(...[cell, ...body.map((row) => row[index])].map(longestPiece)), 0) > LETTERS;
}

export default function rehypeEntries() {
	return (tree) => {
		for (const table of rowsOf(tree, 'table')) {
			if (!isEntries(table)) continue;
			table.properties = { ...table.properties, className: [...classes(table), 'entries'] };
			const names = rowsOf(table, 'th').map((cell) => textOf(cell).trim());
			for (const row of rowsOf(table, 'tr')) {
				rowsOf(row, 'td').forEach((cell, index) => { if (index) cell.properties = { ...cell.properties, 'data-label': names[index] }; });
			}
		}
	};
}
