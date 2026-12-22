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
		const title = lesson.title.startsWith('Chapter ') ? 'Overview' : lesson.title;
		const links = [{ title, url: lesson.url }];
		if (lesson === current) {
			for (const heading of headings) {
				links.push({ title: heading.textContent.trim(), url: lesson.url + '#' + heading.id, heading });
			}
		}
		return links;
	});
}

export function startContents(course, chapter, sections) {
	const rail = document.querySelector('#chapter-rail');
	const sheet = document.querySelector('#chapter-sheet');
	const toggle = document.querySelector('.contents-toggle');
	const locationLink = document.querySelector('.reading-location');
	if (!rail || !sheet || !toggle || !locationLink) return;
	const desktop = matchMedia('(min-width: 50rem)');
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

	function listChapters(container) {
		for (const lesson of chapters) {
			const a = document.createElement('a');
			a.href = lesson.url;
			a.textContent = lesson.chapterTitle;
			container.append(a);
			if (lesson.chapter === current.chapter) {
				a.className = 'current-chapter';
				if (container === rail) container.append(outline);
				else a.setAttribute('aria-current', 'page');
			}
		}
	}
	listChapters(rail);

	let links = [];
	let selected;
	let section;
	let previousY = scrollY;
	function listSections(container) {
		for (const link of links) {
			const a = document.createElement('a');
			a.href = link.url;
			a.textContent = link.title;
			if (link === selected) a.setAttribute('aria-current', 'location');
			// A fetched lesson can repeat IDs from earlier lessons. Jump to the
			// actual heading in the live document and keep its canonical URL.
			a.addEventListener('click', (event) => {
				if (event.metaKey || event.ctrlKey || event.shiftKey || event.altKey) return;
				const loaded = sections.find(({ lesson }) => lesson.url === link.url);
				const target = link.heading ?? loaded?.node.querySelector('.reader-title') ??
					(loaded && document.querySelector('main h1'));
				if (!target) return;
				event.preventDefault();
				sheet.close();
				history.replaceState(history.state, '', link.url);
				target.tabIndex = -1;
				target.focus({ preventScroll: true });
				window.scrollTo({ top: scrollY + target.getBoundingClientRect().top - 88, behavior: 'instant' });
				previousY = scrollY;
				root.classList.remove('compact-header');
			});
			container.append(a);
		}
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
	function layout() {
		sheet.close();
		toggle.setAttribute('aria-controls', desktop.matches ? rail.id : sheet.id);
		if (desktop.matches) {
			toggle.setAttribute('aria-expanded', String(!root.classList.contains('hide-rail')));
			reveal(rail, outline.querySelector('[aria-current]'));
		} else toggle.removeAttribute('aria-expanded');
	}
	toggle.onclick = () => {
		if (desktop.matches) {
			root.classList.toggle('hide-rail');
			layout();
		} else {
			sheet.showModal();
			showChapters(false);
		}
	};
	desktop.addEventListener('change', layout);
	layout();
	root.classList.add('has-contents');
	toggle.hidden = locationLink.hidden = rail.hidden = false;

	// Share the continuous reader's animation frame and active lesson.
	return (active) => {
		if (sheet.open) return;
		if (Math.abs(scrollY - previousY) > 6) {
			root.classList.toggle('compact-header', scrollY > 100 && scrollY > previousY);
			previousY = scrollY;
		}
		if (active !== section) {
			section = active;
			const headings = active.node.querySelectorAll('h2[id]');
			links = sectionLinks(chapter, active.lesson, headings);
			outline.replaceChildren();
			listSections(outline);
		}
		let index = links.findIndex((link) => link.url === active.lesson.url);
		for (let i = index + 1; links[i]?.heading; i++) {
			if (links[i].heading.getBoundingClientRect().top <= Math.max(100, innerHeight * .22)) index = i;
		}
		if (selected === links[index]) return;
		selected = links[index];
		locationLink.querySelector('strong').textContent = selected.title;
		outline.querySelector('[aria-current]')?.removeAttribute('aria-current');
		try {
			localStorage.setItem('openlearn-reading-section', selected.url);
		} catch { /* Storage is optional. */ }
		const item = outline.children[index];
		item.setAttribute('aria-current', 'location');
		reveal(rail, item);
	};
}
