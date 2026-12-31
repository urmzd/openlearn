// Contents: the chapter list beside the text on wide screens and in a sheet
// on a phone. Both follow the section and the heading on screen.
import { bookLinks, chapterRows, headingRows, sectionRows } from '../lib/contents.mjs';
import { startSheet } from './sheet.mjs';
import { WIDE } from './chrome.mjs';

export function startContents({ course, sections, go, isRead }) {
	const rail = document.querySelector('#chapter-rail');
	const sheet = document.querySelector('#chapter-sheet');
	const toggles = document.querySelectorAll('.contents-toggle, .bar-contents');
	if (!rail || !sheet) return;
	const root = document.documentElement;
	const desktop = matchMedia(WIDE);
	const railRows = rail.querySelector('.contents-rows');
	const rows = sheet.querySelector('.contents-rows');
	const views = sheet.querySelectorAll('.segments > button');
	let place;
	let headings = [];
	let heading = -1;
	startSheet(sheet);

	// The server lists the first book that holds a shared section. The reader
	// may have come from another.
	const home = rail.querySelector('.book-home');
	home.href = course.href;
	home.textContent = course.title;
	for (const links of document.querySelectorAll('.book-links')) links.innerHTML = bookLinks(course);

	function reveal(container, scroller = container) {
		const item = container.querySelector('[aria-current="location"]') ?? container.querySelector('[aria-current="page"]') ?? container.querySelector('[aria-current]');
		if (!item) return;
		const bounds = scroller.getBoundingClientRect();
		const box = item.getBoundingClientRect();
		if (box.top < bounds.top + 48 || box.bottom > bounds.bottom - 48) scroller.scrollTop += box.top - bounds.top - (bounds.height - box.height) / 2;
	}
	const outline = (rowsOf = sectionRows) => rowsOf({ chapter: place.chapter, lesson: place.lesson, heading, isRead, headings: headings.map((node) => ({ id: node.id, title: node.textContent.trim() })) });
	function drawRail() {
		if (!desktop.matches) return;
		railRows.innerHTML = chapterRows({ course, lesson: place.lesson, isRead, open: outline(place.chapter.length > 1 ? sectionRows : headingRows) });
		reveal(railRows, rail);
	}
	function drawSheet(all) {
		views[0].setAttribute('aria-pressed', String(!all));
		views[1].setAttribute('aria-pressed', String(all));
		rows.innerHTML = all ? chapterRows({ course, lesson: place.lesson, isRead }) : outline();
		reveal(rows);
	}
	views[0].addEventListener('click', () => drawSheet(false));
	views[1].addEventListener('click', () => drawSheet(true));

	// Rows are links. Inside the loaded chapter they move the page instead.
	function press(event) {
		const link = event.target.closest?.('a.row');
		if (!link || event.metaKey || event.ctrlKey || event.shiftKey || event.altKey) return;
		const target = link.dataset.heading !== undefined ? headings[Number(link.dataset.heading)] : undefined;
		const loaded = sections.find(({ lesson }) => lesson.key === link.dataset.key);
		if (!target && !loaded) return;
		event.preventDefault();
		sheet.close();
		if (target) go(place.lesson, target);
		else go(loaded.lesson);
	}
	rail.addEventListener('click', press);
	rows.addEventListener('click', press);

	function describe() {
		for (const toggle of toggles) {
			if (!desktop.matches) { toggle.removeAttribute('aria-expanded'); continue; }
			toggle.setAttribute('aria-expanded', String(!root.classList.contains('hide-rail')));
		}
	}
	for (const toggle of toggles) {
		// Without this script the control is a link to the book's contents page.
		toggle.setAttribute('role', 'button');
		toggle.addEventListener('keydown', (event) => { if (event.key === ' ') { event.preventDefault(); toggle.click(); } });
		toggle.addEventListener('click', (event) => {
			event.preventDefault();
			if (desktop.matches) {
				root.classList.toggle('hide-rail');
				drawRail();
				describe();
			} else {
				sheet.showModal();
				drawSheet(false);
			}
		});
	}
	desktop.addEventListener('change', () => { sheet.close(); describe(); if (place) drawRail(); });
	describe();

	// Called once a frame while the page moves.
	function follow(next, node, changed) {
		if (changed) {
			place = next;
			headings = [...node.querySelectorAll('h2[id]')];
		}
		let index = -1;
		headings.forEach((item, i) => { if (item.getBoundingClientRect().top <= Math.max(120, innerHeight * .25)) index = i; });
		if (!changed && index === heading) return;
		heading = index;
		drawRail();
		try {
			localStorage.setItem('openlearn-reading-section', place.lesson.url + (headings[heading] ? `#${headings[heading].id}` : ''));
		} catch { /* Storage is optional. */ }
	}
	return { follow, refresh: () => { if (place) drawRail(); } };
}
