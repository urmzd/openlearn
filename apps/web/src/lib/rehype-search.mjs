// Search results quote the page. KaTeX writes each formula twice, as TeX source
// and as laid-out symbols, so a quote would read "$\mathrm{bpb}$bpb". Search
// skips the source, and skips a display formula, which has no reading as text.
// Table cells have no space between them, so a quote would join their words.
const classes = (node) => node.properties?.className ?? [];

function skip(node) {
	for (const child of node.children ?? []) {
		if (child.type !== 'element') continue;
		if (child.tagName === 'td' || child.tagName === 'th') child.children.push({ type: 'text', value: ' ' });
		if (['katex-mathml', 'katex-display'].some((name) => classes(child).includes(name))) child.properties['data-pagefind-ignore'] = 'all';
		else skip(child);
	}
}

export default function rehypeSearch() {
	return skip;
}
