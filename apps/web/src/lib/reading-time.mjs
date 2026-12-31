// An estimate for planning a session: prose at 220 words a minute, code at 30
// lines a minute. It never claims less than one minute.
export function readingMinutes(markdown) {
	let codeLines = 0;
	const prose = markdown
		.replace(/^---\n[\s\S]*?\n---\n/, '')
		.replace(/^[ \t]*(```|~~~)[^\n]*\n([\s\S]*?)^[ \t]*\1[ \t]*$/gm, (_, fence, code) => {
			codeLines += code.split('\n').filter((line) => line.trim()).length;
			return '';
		})
		.replace(/<[^>]+>/g, ' ')
		.replace(/!?\[([^\]]*)\]\([^)]*\)/g, '$1');
	const words = prose.match(/[\p{L}\p{N}][\p{L}\p{N}'’.-]*/gu)?.length ?? 0;
	return Math.max(1, Math.round(words / 220 + codeLines / 30));
}
