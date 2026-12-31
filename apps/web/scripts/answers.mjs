// The books write an answer as a <details> block with its text right under the
// summary. Markdown reads that text as HTML, so `code` and **bold** would show
// their marks. A blank line on each side makes it Markdown again. The lines keep
// their indent, so an answer stays inside its list item.
export function openAnswer(line) {
	const start = line.match(/^(\s*)(<details>\s*<summary>.*?<\/summary>)(.*)$/);
	if (start) {
		const [, indent, head, rest] = start;
		return [indent + head, '', ...(rest.trim() ? openAnswer(indent + rest.trim()) : [])];
	}
	const end = line.match(/^(\s*)(.*?)\s*<\/details>\s*$/);
	if (end) {
		const [, indent, text] = end;
		return [...(text ? [indent + text] : []), '', `${indent}</details>`];
	}
	return [line];
}
