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
	const sheet = document.querySelector('#chapter-sheet');
	const place = document.querySelector('.reader-place');
	const openers = [place, document.querySelector('.contents-toggle')];
	if (!sheet || openers.includes(null)) return;
	const rows = sheet.querySelector('nav');
	const options = sheet.querySelectorAll('.contents-options > button');
	const current = chapter[0];
	const chapters = chapterLinks(course);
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
			if (lesson.chapter === current.chapter) a.setAttribute('aria-current', 'page');
		}
		if (!course.glossary) return;
		const glossary = document.createElement('a');
		glossary.href = course.glossary;
		glossary.textContent = 'Glossary';
		container.append(glossary);
	}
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
		place.querySelector('small').textContent = placeOf(course, lesson).count;
	}

	function reveal(item) {
		if (!item) return;
		const bounds = rows.getBoundingClientRect();
		const rect = item.getBoundingClientRect();
		rows.scrollTop += rect.top - bounds.top - (bounds.height - rect.height) / 2;
	}

	function showChapters(all) {
		options[0].setAttribute('aria-pressed', String(!all));
		options[1].setAttribute('aria-pressed', String(all));
		rows.replaceChildren();
		if (all) listChapters(rows);
		else listSections(rows);
		reveal(rows.querySelector('[aria-current]'));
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
	// A press outside the sheet closes it.
	sheet.onclick = (event) => {
		const box = sheet.getBoundingClientRect();
		if (event.target === sheet && (event.clientY < box.top || event.clientX > box.right)) sheet.close();
	};

	for (const opener of openers) {
		opener.setAttribute('role', 'button');
		opener.setAttribute('aria-haspopup', 'dialog');
		const open = (event) => {
			event.preventDefault();
			sheet.showModal();
			showChapters(false);
		};
		opener.addEventListener('click', (event) => { if (plain(event)) open(event); });
		opener.addEventListener('keydown', (event) => { if (event.key === ' ') open(event); });
	}

	// Share the continuous reader's animation frame and active lesson.
	return (active) => {
		if (sheet.open) return;
		if (active !== section) {
			section = active;
			links = sectionLinks(chapter, active.lesson, active.node.querySelectorAll('h2[id]'));
			pointSteps(active.lesson);
		}
		let index = links.findIndex((link) => link.url === active.lesson.url);
		for (let i = index + 1; links[i]?.heading; i++) {
			if (links[i].heading.getBoundingClientRect().top <= Math.max(100, innerHeight * .22)) index = i;
		}
		if (selected === links[index]) return;
		selected = links[index];
		place.querySelector('strong').textContent = selected.heading ? selected.title : placeOf(course, active.lesson).title;
	};
}
