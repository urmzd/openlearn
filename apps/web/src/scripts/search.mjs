// Search results come from Pagefind's own interface. A match in a page's
// opening repeats the page title above its excerpt; mark it so the styles can
// leave the title out and keep the excerpt as the link.
export function startSearch() {
	const box = document.querySelector('#starlight__search');
	if (!box) return;
	new MutationObserver(() => {
		box.querySelector('input:not([aria-label])')?.setAttribute('aria-label', 'Search the library');
		for (const result of box.querySelectorAll('.pagefind-ui__result:not([data-seen])')) {
			const [title, ...matches] = result.querySelectorAll('.pagefind-ui__result-link');
			if (!title || !matches.length) continue;
			result.dataset.seen = '';
			for (const match of matches) {
				if (match.textContent.trim() === title.textContent.trim()) match.closest('.pagefind-ui__result-nested')?.setAttribute('data-same-title', '');
			}
		}
	}).observe(box, { childList: true, subtree: true });
}
