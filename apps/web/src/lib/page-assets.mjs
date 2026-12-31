// Code blocks bring their stylesheet and script inside the text. The reader
// adds a section by parsing its page, and a script from a parsed page never
// runs, so its Copy buttons would do nothing. Each file is taken out of the
// text and made again in the head, once: a second copy of the stylesheet would
// restyle the whole page.
const ASSETS = 'link[rel="stylesheet"], script[src]';
const urlOf = (node) => node.getAttribute('href') ?? node.getAttribute('src');

export function adoptAssets(content, doc = document) {
	const loaded = new Set([...doc.querySelectorAll(ASSETS)].map(urlOf));
	for (const node of content.querySelectorAll(ASSETS)) {
		node.remove();
		if (loaded.has(urlOf(node))) continue;
		loaded.add(urlOf(node));
		const copy = doc.createElement(node.localName);
		for (const { name, value } of node.attributes) copy.setAttribute(name, value);
		doc.head.append(copy);
	}
}
