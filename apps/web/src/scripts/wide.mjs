// Only a formula wider than its line becomes its own sideways scroll, because
// an inline formula cannot wrap inside a long product or list. Every other
// formula keeps its normal inline flow. A table or an equation that scrolls
// takes the focus, so the arrow keys reach it. One that fits is not a stop.
// A block that waits for a new style (restyle.mjs) is fitted when its turn comes.
const isReady = (node) => !node.closest('[style*="content-visibility"]');

export function fitWide(scope) {
	const find = (selector) => [...(scope.matches(selector) ? [scope] : []), ...scope.querySelectorAll(selector)].filter(isReady);
	const formulas = find('.katex:not(.katex-display .katex)');
	for (const math of formulas) math.classList.remove('katex-scroll');
	const wide = formulas.filter((math) => {
		const line = math.closest('p, li, td, th, dd, blockquote, .sl-markdown-content');
		return line && math.getBoundingClientRect().width > line.getBoundingClientRect().width;
	});
	for (const math of wide) math.classList.add('katex-scroll');
	const boxes = find('table, .katex-display').map((box) => [box, box.scrollWidth > box.clientWidth]);
	for (const [box, scrolls] of boxes) {
		if (scrolls) box.tabIndex = 0;
		else box.removeAttribute('tabindex');
	}
}
