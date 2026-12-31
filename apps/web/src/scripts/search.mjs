// The library's search. Names answer at once from the catalogue; the text index
// loads when the reader first searches.
import { answers, findSections, findTitles, marked, ownerOf } from '../lib/search.mjs';

const el = (tag, className, ...children) => {
	const node = document.createElement(tag);
	if (className) node.className = className;
	node.append(...children.filter((child) => child !== undefined && child !== null));
	return node;
};
const json = async (url) => { const response = await fetch(url); if (!response.ok) throw new Error(url); return response.json(); };
const once = (load) => { let value; return () => (value ??= load().catch((error) => { value = undefined; throw error; })); };
const catalogue = once(() => json('/app/catalog.json'));
const pictures = once(() => json('/app/covers.json').catch(() => ({})));
const index = once(async () => {
	const url = '/pagefind/pagefind.js';
	const engine = await import(/* @vite-ignore */ url);
	await engine.options({ excerptLength: 22 });
	return engine;
});

const FIRST = 6;
const names = (text, query) => marked(text, query).map(([piece, hit]) => (hit ? el('mark', '', piece) : piece));

// The index marks its words as HTML. Keep the marks and take the rest as text.
function passage(html) {
	const parsed = new DOMParser().parseFromString(html, 'text/html');
	return [...parsed.body.childNodes].map((node) => (node.nodeName === 'MARK' ? el('mark', '', node.textContent) : node.textContent));
}

function result({ href, picture, title, book, text }) {
	const link = el('a', 'result');
	link.href = href;
	const thumb = el('span', 'result-cover');
	if (picture) {
		const image = el('img');
		Object.assign(image, { src: picture, alt: '', loading: 'lazy', width: 40, height: 60 });
		thumb.append(image);
	}
	link.append(thumb, el('span', 'result-words', el('strong', '', ...title), book && el('small', '', book), text && el('span', 'result-text', ...text)));
	return el('li', '', link);
}

// A group shows its first results and offers the rest.
function group(title, rows, draw) {
	const list = el('ol', 'result-list');
	const section = el('section', 'result-group', el('h2', '', title), list);
	let shown = 0;
	const more = el('button', 'result-more');
	more.type = 'button';
	const add = async () => {
		const next = rows.slice(shown, shown + FIRST);
		shown += next.length;
		more.textContent = `Show ${Math.min(FIRST, rows.length - shown)} more`;
		more.hidden = shown >= rows.length;
		list.append(...await Promise.all(next.map(draw)));
	};
	more.addEventListener('click', async () => {
		const at = list.children.length;
		await add();
		list.children[at]?.querySelector('a').focus();
	});
	section.append(more);
	return add().then(() => section);
}

export function startSearch(root, { shelf, address = false, active } = {}) {
	const input = root.querySelector('input');
	const results = root.querySelector('[data-search-results]');
	const count = root.querySelector('[data-search-count]');
	const marksOf = (html) => [...html.matchAll(/<mark>(.*?)<\/mark>/g)].map(([, word]) => word);
	let turn = 0;

	async function run() {
		const query = input.value.trim();
		const mine = ++turn;
		const stale = () => mine !== turn;
		if (address) {
			const url = new URL(location.href);
			if (query) url.searchParams.set('q', query); else url.searchParams.delete('q');
			history.replaceState(history.state, '', url);
		}
		if (!query) {
			results.hidden = true;
			results.replaceChildren();
			count.textContent = '';
			shelf?.(null);
			return;
		}
		const [{ courses }, covers] = await Promise.all([catalogue(), pictures()]);
		if (stale()) return;
		const titles = findTitles(courses, query);
		const sections = findSections(courses, query);
		shelf?.(titles.map((course) => course.id));
		const groups = [];
		if (!shelf && titles.length) groups.push(await group('Titles', titles, (course) => result({ href: course.href, picture: covers[course.id], title: names(course.title, query), text: [course.description] })));
		if (sections.length) groups.push(await group('Chapters and sections', sections, ({ lesson, course }) => result({ href: lesson.url, picture: covers[course.id], title: names(lesson.title, query), book: course.title })));
		if (stale()) return;
		results.replaceChildren(...groups);
		results.hidden = false;

		// The text comes second. A section already named above is not repeated.
		let pages = [];
		try {
			const engine = await index();
			const found = await engine.debouncedSearch(query, {}, 120);
			if (!found || stale()) return;
			const named = new Set(sections.slice(0, FIRST).map(({ lesson }) => lesson.url));
			pages = found.results;
			const data = new Map();
			const read = (page) => { if (!data.has(page.id)) data.set(page.id, page.data()); return data.get(page.id); };
			// Look at enough pages to drop the repeats before the first are drawn.
			const head = await Promise.all(pages.slice(0, FIRST * 3).map(async (page) => ({ page, ...await read(page) })));
			if (stale()) return;
			const good = head.filter(({ excerpt, sub_results: parts = [] }) => answers([excerpt, ...parts.map((part) => part.excerpt)].flatMap(marksOf), query));
			if (!good.length) pages = [];
			const rest = good.length ? [...good.filter(({ url }) => !named.has(url) && url !== '/').map(({ page }) => page), ...pages.slice(FIRST * 3)] : [];
			if (rest.length) {
				const section = await group('In the text', rest, async (page) => {
					const { url, meta, excerpt, sub_results: parts = [] } = await read(page);
					const best = parts.reduce((top, part) => ((part.excerpt.match(/<mark>/g)?.length ?? 0) > (top?.excerpt.match(/<mark>/g)?.length ?? 0) ? part : top), undefined);
					const { course, lesson } = ownerOf(courses, url, active);
					return result({ href: (best?.url ?? url).replace(/#_top$/, ''), picture: covers[course?.id], title: names(lesson?.title ?? meta.title, query), book: course?.title, text: passage(best?.excerpt ?? excerpt) });
				});
				if (stale()) return;
				results.append(section);
			}
		} catch { /* Titles and names still answer when the text index is missing. */ }
		const total = titles.length + sections.length + pages.length;
		if (!total) results.replaceChildren(el('p', 'result-none', `Nothing matches “${query}”. Try one word, or a broader one.`));
		count.textContent = total ? `${titles.length} titles, ${sections.length} chapters and sections, ${pages.length} pages of text` : 'No results';
	}

	input.addEventListener('input', run);
	input.addEventListener('keydown', (event) => {
		if (event.key === 'Enter') { event.preventDefault(); if (matchMedia('(pointer: coarse)').matches) input.blur(); }
		if (event.key === 'Escape' && input.value) { event.preventDefault(); event.stopPropagation(); input.value = ''; run(); }
	});
	// Down and up move through the results, from the field and back to it.
	root.addEventListener('keydown', (event) => {
		if (event.key !== 'ArrowDown' && event.key !== 'ArrowUp') return;
		const stops = [input, ...root.querySelectorAll('.searching .book:not([hidden]) a, a.result')];
		const at = stops.indexOf(document.activeElement);
		const next = stops[at + (event.key === 'ArrowDown' ? 1 : -1)];
		if (at < 0 || !next) return;
		event.preventDefault();
		next.focus();
	});
	if (address) {
		const read = () => { input.value = new URL(location.href).searchParams.get('q')?.slice(0, 120) ?? ''; if (input.value || !results.hidden) run(); };
		read();
		addEventListener('pageshow', (event) => { if (event.persisted) read(); });
	}
	return { focus: () => { input.focus(); input.select(); }, run };
}

// On the shelf the titles that match stay as covers. Elsewhere a dialog opens.
export function startSearches(active) {
	const page = document.querySelector('.shelf[data-search]');
	let open;
	if (page) {
		const books = [...document.querySelectorAll('.book-list [data-course]')];
		const list = document.querySelector('.book-list');
		const named = document.querySelector('.shelf-titles');
		const browse = document.querySelector('.shelf-browse');
		const last = document.querySelector('#continue-card');
		const all = [...books];
		const tabs = [...document.querySelectorAll('[data-kind-tab]')];
		const show = (kind) => {
			for (const tab of tabs) tab.setAttribute('aria-pressed', String(tab.dataset.kindTab === kind));
			for (const book of all) book.hidden = kind !== 'all' && book.dataset.kind !== kind;
			const url = new URL(location.href);
			if (kind === 'all') url.searchParams.delete('show'); else url.searchParams.set('show', kind);
			history.replaceState(history.state, '', url);
		};
		let kind = tabs.find((tab) => tab.dataset.kindTab === new URL(location.href).searchParams.get('show'))?.dataset.kindTab ?? 'all';
		for (const tab of tabs) tab.addEventListener('click', () => { kind = tab.dataset.kindTab; show(kind); });
		show(kind);
		const search = startSearch(page, { address: true, active, shelf(ids) {
			browse.hidden = ids !== null;
			document.documentElement.classList.toggle('searching', ids !== null);
			if (last) last.classList.toggle('waiting', ids !== null);
			list.hidden = ids !== null && !ids.length;
			named.hidden = !ids?.length;
			if (ids === null) { list.append(...all); show(kind); return; }
			for (const book of all) book.hidden = !ids.includes(book.dataset.course);
			list.append(...ids.map((id) => all.find((book) => book.dataset.course === id)).filter(Boolean));
		} });
		open = () => search.focus();
	} else {
		const button = document.querySelector('.search-button');
		const dialog = document.querySelector('.search-dialog');
		if (!button || !dialog) return;
		const search = startSearch(dialog.querySelector('[data-search]'), { active });
		open = () => { if (!dialog.open) dialog.showModal(); search.focus(); };
		button.addEventListener('click', open);
		dialog.querySelector('.search-close').addEventListener('click', () => dialog.close());
		dialog.addEventListener('click', (event) => {
			// A press on the backdrop closes it. So does a result on this same page.
			if (event.target === dialog || event.target.closest('a.result')?.pathname === location.pathname) dialog.close();
		});
	}
	addEventListener('keydown', (event) => {
		const typing = event.target.closest?.('input, textarea, select, [contenteditable]');
		if ((event.key.toLowerCase() === 'k' && (event.metaKey || event.ctrlKey)) || (event.key === '/' && !typing && !event.metaKey && !event.ctrlKey && !event.altKey)) {
			event.preventDefault();
			open();
		}
	});
}
