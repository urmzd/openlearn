// A table on a phone has narrow columns, and code in one was cut in the middle
// of a word: "math.p" and "i". In a table, code breaks only where its parts
// meet, after a mark such as _ or a full stop. A short piece stays whole, and a
// number is never cut. Plain words break after a slash, which a browser does not
// do: "producers/consumers" held a whole column open.
const SHORT = 8;
const JOINT = /([A-Za-z\d][_./:,)\]=-]+)(?=\w)/g;
export const SLASH = /\p{L}\/(?=\p{L})/gu;

export function joints(text, mark = JOINT) {
	return text.split(/(\s+)/).flatMap((word) => {
		if (word.length <= SHORT) return [word];
		const parts = [];
		let last = 0;
		for (const { index, 0: joint } of word.matchAll(mark)) {
			const end = index + joint.length;
			if (/\d/.test(word[end]) && /\d[.,:]$|\de-$/.test(word.slice(0, end))) continue;
			parts.push(word.slice(last, end), null);
			last = end;
		}
		return [...parts, word.slice(last)];
	}).reduce((all, part) => {
		if (typeof part === 'string' && typeof all.at(-1) === 'string') all.push(all.pop() + part);
		else all.push(part);
		return all;
	}, []);
}

function mark(node, inCode) {
	node.children = node.children.flatMap((child) => {
		if (child.type === 'element' && !child.properties?.className?.includes('katex')) mark(child, inCode || child.tagName === 'code');
		if (child.type !== 'text') return [child];
		return joints(child.value, inCode ? JOINT : SLASH).map((part) => part === null ? { type: 'element', tagName: 'wbr', properties: {}, children: [] } : { type: 'text', value: part });
	});
}

function cells(node) {
	for (const child of node.children ?? []) {
		if (child.tagName === 'td' || child.tagName === 'th') mark(child, false);
		else cells(child);
	}
}

export default function rehypeCodeJoints() {
	return cells;
}
