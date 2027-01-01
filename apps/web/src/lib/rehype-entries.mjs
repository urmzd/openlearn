// A table of sentences does not fit a phone: a reader had to drag it sideways
// for every row. Such a table gets class="entries" and a name on each cell, so a
// phone can set a row as an entry, like a phrase. A table of short values, such
// as numbers or letters, is for scanning and stays a table.
const PHONE = 350;
const WORDS = 12;

const classes = (node) => node.properties?.className ?? [];
const rowsOf = (node, name) => (node.children ?? []).flatMap((child) => (child.type !== 'element' ? [] : child.tagName === name ? [child] : rowsOf(child, name)));

// The text of a cell as it shows. KaTeX also holds the source of each formula.
function textOf(node) {
	if (node.type === 'text') return node.value;
	if (classes(node).includes('katex-mathml')) return '';
	return (node.children ?? []).map(textOf).join('');
}

// About how wide the longest piece of a cell is that cannot break, in pixels.
const wide = /[\u2e80-\uffef]/;
function pieceWidth(node, letter, inCode = false) {
	if (node.type === 'text') {
		const pieces = node.value.split(inCode ? /\s+|(?<=[_./:,-])/ : /\s+|(?<=[-/])/);
		return Math.max(0, ...pieces.map((piece) => (wide.test(piece) ? 2 : piece.length) * (inCode ? 8.3 : letter)));
	}
	if (classes(node).includes('katex-mathml')) return 0;
	if (classes(node).includes('katex')) return textOf(node).length * letter;
	return Math.max(0, ...(node.children ?? []).map((child) => pieceWidth(child, letter, inCode || node.tagName === 'code')));
}

export function isEntries(table) {
	const head = rowsOf(table, 'th');
	const body = rowsOf(table, 'tr').map((row) => rowsOf(row, 'td')).filter((row) => row.length);
	if (head.length < 3 || !body.length || classes(table).some((name) => name === 'phrases' || name === 'practice')) return false;
	if (body.some((row) => row.length !== head.length)) return false;
	// A name must work as plain text beside its value.
	if (head.slice(1).some((cell) => !textOf(cell).trim() || rowsOf(cell, 'span').some((span) => classes(span).includes('katex')))) return false;
	const values = body.flatMap((row) => row.slice(1)).map((cell) => textOf(cell).trim().length);
	if (values.reduce((sum, length) => sum + length, 0) / values.length < WORDS) return false;
	const widths = head.map((cell, index) => Math.max(pieceWidth(cell, 8), ...body.map((row) => pieceWidth(row[index], 7.4))) + 16);
	// A fourth or later column is often a note. Squeezed, it makes every row tall.
	if (head.length > 3) widths.push(Math.max(widths.pop(), 176));
	return widths.reduce((sum, width) => sum + width, 0) > PHONE;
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
