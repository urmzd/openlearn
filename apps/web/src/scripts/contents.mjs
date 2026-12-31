import { overview, placeOf, stepsFrom } from '../lib/book-nav.mjs';
import { showBars } from './bars.mjs';

// Chapter numbers and lesson order belong to the selected book, including
// when a shared lesson was reached through a different book.
export function chapterLinks(course) {
	const chapters = new Map();
	for (const lesson of course.lessons) {
		if (lesson.url === course.href || chapters.has(lesson.chapter)) continue;
		chapters.set(lesson.chapter, lesson);
	}
	return [...chapters.values()];
}

export function sectionLinks(chapter, current, headings) {
	return chapter.flatMap((lesson) => {
		const title = overview(lesson) ?? lesson.title;
		const links = [{ title, url: lesson.url, lesson }];
		if (lesson === current) {
			for (const heading of headings) {
				links.push({ title: heading.textContent.trim(), url: lesson.url + '#' + heading.id, heading });
			}
		}
		return links;
	});
}

const plain = (event) => !(event.metaKey || event.ctrlKey || event.shiftKey || event.altKey);

export function startContents(course, chapter, sections, isRead = () => false) {
	const rail = document.querySelector('#chapter-rail');
	const sheet = document.querySelector('#chapter-sheet');
	const toggle = document.querySelector('.contents-toggle');
	const locationLink = document.querySelector('.reading-location');
	const place = document.querySelector('.reader-place');
	if (!rail || !sheet || !toggle || !locationLink || !place) return;
	const rows = sheet.querySelector('nav');
	const options = sheet.querySelectorAll('.contents-options > button');
	const root = document.documentElement;
	const current = chapter[0];
	const chapters = chapterLinks(course);
	const outline = document.createElement('div');
	const book = document.createElement('a');
	book.href = course.href;
	book.textContent = course.title;
	book.className = 'book-home';
	rail.append(book);
	locationLink.href = course.href;
	locationLink.querySelector('small').textContent = current.chapterTitle;
	sheet.querySelector('strong').textContent = current.chapterTitle;
	// A shared section was built under its first book. Name the one being read.
	for (const link of document.querySelectorAll('[data-book-link]')) {
		link.href = course.href;
		(link.querySelector('span') ?? link).textContent = course.title;
	}

	function mark(a, read) {
		if (!read) return;
		a.dataset.read = '';
		a.setAttribute('aria-description', 'Read');
	}

	function listChapters(container) {
		for (const lesson of chapters) {
			const a = document.createElement('a');
			a.href = lesson.url;
			a.textContent = lesson.chapterTitle;
			mark(a, course.lessons.filter((item) => item.chapter === lesson.chapter).every((item) => isRead(item.key)));
			container.append(a);
			if (lesson.chapter === current.chapter) {
				a.className = 'current-chapter';
				if (container === rail) container.append(outline);
				else a.setAttribute('aria-current', 'page');
			}
		}
		if (!course.glossary) return;
		const glossary = document.createElement('a');
		glossary.href = course.glossary;
		glossary.textContent = 'Glossary';
		container.append(glossary);
	}
	listChapters(rail);

	// A fetched lesson can repeat IDs from earlier lessons. Jump to the actual
	// heading in the live document and keep its canonical URL.
	function jump(target, url) {
		history.replaceState(history.state, '', url);
		target.tabIndex = -1;
		target.focus({ preventScroll: true });
		window.scrollTo({ top: scrollY + target.getBoundingClientRect().top - 88, behavior: 'instant' });
		showBars();
	}
	const titleOf = (url) => {
		const loaded = sections.find(({ lesson }) => lesson.url === url);
		return loaded && (loaded.node.querySelector('.reader-title') ?? document.querySelector('main h1'));
	};

	let links = [];
	let selected;
	let section;
	function listSections(container) {
		for (const link of links) {
			const a = document.createElement('a');
			a.href = link.url;
			a.textContent = link.title;
			if (link.heading) a.className = 'heading-link';
			else mark(a, isRead(link.lesson.key));
			if (link === selected) a.setAttribute('aria-current', 'location');
			a.addEventListener('click', (event) => {
				const target = link.heading ?? titleOf(link.url);
				if (!target || !plain(event)) return;
				event.preventDefault();
				sheet.close();
				jump(target, link.url);
			});
			container.append(a);
		}
	}

	// Previous and Next scroll to a section that is already on the page. The
	// next chapter, or a section not loaded yet, opens as a page.
	const steps = document.querySelectorAll('[data-step], [data-end="prev"]');
	for (const link of steps) {
		link.addEventListener('click', (event) => {
			const target = titleOf(link.pathname);
			if (!target || !plain(event)) return;
			event.preventDefault();
			jump(target, link.pathname);
		});
	}
	function pointSteps(lesson) {
		const to = stepsFrom(course, lesson);
		for (const link of steps) {
			const step = to[link.dataset.step ?? link.dataset.end];
			link.hidden = !step;
			if (!step) continue;
			link.href = step.url;
			link.title = `${step.label}: ${step.title}`;
			link.setAttribute('aria-label', link.title);
		}
		const { within, count } = placeOf(course, lesson);
		place.querySelector('[data-within]').textContent = within;
		place.querySelector('[data-count]').textContent = count;
	}

	function reveal(container, item) {
		if (!item) return;
		const bounds = container.getBoundingClientRect();
		const rect = item.getBoundingClientRect();
		if (container === rows || rect.top < bounds.top || rect.bottom > bounds.bottom) {
			container.scrollTop += rect.top - bounds.top - (bounds.height - rect.height) / 2;
		}
	}

	function showChapters(all) {
		options[0].setAttribute('aria-pressed', String(!all));
		options[1].setAttribute('aria-pressed', String(all));
		rows.replaceChildren();
		if (all) listChapters(rows);
		else listSections(rows);
		reveal(rows, rows.querySelector('[aria-current]'));
	}
	options[0].onclick = () => showChapters(false);
	options[1].onclick = () => showChapters(true);
	const handle = sheet.querySelector('.sheet-handle');
	handle.querySelector(':scope > button').onclick = () => sheet.close();
	let startY;
	handle.onpointerdown = (event) => {
		if (event.target.closest('button')) return;
		startY = event.clientY;
		handle.setPointerCapture(event.pointerId);
	};
	handle.onpointerup = (event) => {
		if (handle.hasPointerCapture(event.pointerId) && event.clientY - startY > 45) sheet.close();
	};
	sheet.onclick = (event) => {
		if (event.target === sheet && event.clientY < sheet.getBoundingClientRect().top) sheet.close();
	};

	// A phone opens the sheet from the reading bar, or from the header when it
	// is on its side. A wide screen shows the rail, and its header button hides it.
	place.setAttribute('role', 'button');
	place.setAttribute('aria-haspopup', 'dialog');
	const openSheet = () => { sheet.showModal(); showChapters(false); };
	place.addEventListener('click', (event) => {
		if (!plain(event)) return;
		event.preventDefault();
		openSheet();
	});
	place.addEventListener('keydown', (event) => {
		if (event.key !== ' ') return;
		event.preventDefault();
		openSheet();
	});
	const desktop = matchMedia('(min-width: 50rem) and (min-height: 30rem)');
	function layout() {
		sheet.close();
		toggle.setAttribute('aria-controls', desktop.matches ? rail.id : sheet.id);
		if (desktop.matches) toggle.setAttribute('aria-expanded', String(!root.classList.contains('hide-rail')));
		else toggle.removeAttribute('aria-expanded');
		if (desktop.matches) reveal(rail, outline.querySelector('[aria-current]'));
	}
	toggle.onclick = () => {
		if (!desktop.matches) { openSheet(); return; }
		root.classList.toggle('hide-rail');
		layout();
	};
	desktop.addEventListener('change', layout);
	layout();
	root.classList.add('has-contents');
	toggle.hidden = locationLink.hidden = rail.hidden = false;

	// Share the continuous reader's animation frame and active lesson.
	return (active) => {
		if (sheet.open) return;
		if (active !== section) {
			section = active;
			const headings = active.node.querySelectorAll('h2[id]');
			links = sectionLinks(chapter, active.lesson, headings);
			outline.replaceChildren();
			listSections(outline);
			pointSteps(active.lesson);
		}
		let index = links.findIndex((link) => link.url === active.lesson.url);
		for (let i = index + 1; links[i]?.heading; i++) {
			if (links[i].heading.getBoundingClientRect().top <= Math.max(100, innerHeight * .22)) index = i;
		}
		if (selected === links[index]) return;
		selected = links[index];
		locationLink.querySelector('strong').textContent = selected.title;
		place.querySelector('strong').textContent = selected.heading ? selected.title : placeOf(course, active.lesson).title;
		outline.querySelector('[aria-current]')?.removeAttribute('aria-current');
		try {
			localStorage.setItem('openlearn-reading-section', selected.url);
		} catch { /* Storage is optional. */ }
		const item = outline.children[index];
		item.setAttribute('aria-current', 'location');
		reveal(rail, item);
	};
}
