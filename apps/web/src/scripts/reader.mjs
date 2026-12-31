// The reading surface: one chapter scrolls as one page.
//
// When the reader nears the end of a section, the next section of the same
// chapter is fetched and appended below it, and the address bar follows
// whichever section is on screen. A chapter ends with a card that links to
// the next chapter, so a break between chapters is a choice. Next in the
// reading bar moves one section forward from anywhere in the text. Reaching
// the end of a section marks it read.
//
// Everything here enhances server-rendered pages: without JavaScript each
// section is still its own page with previous and next links.

import { duration, placeOf, positionOf } from '../lib/book.mjs';
import { icon } from '../lib/icons.mjs';
import { startChrome, startSteps } from './chrome.mjs';
import { startContents } from './contents.mjs';
import { startExercises } from './exercises.mjs';

const clamp = (n) => Math.min(1, Math.max(0, n));
function el(tag, className, text) {
	const node = document.createElement(tag);
	if (className) node.className = className;
	if (text !== undefined) node.textContent = text;
	return node;
}

// Mermaid takes hex colours, so each reader token is resolved through a
// canvas. The map matches mermaid_theme() in scripts/figures/brand.py.
function resolve(css) {
	const ctx = document.createElement('canvas').getContext('2d');
	ctx.fillStyle = css;
	ctx.fillRect(0, 0, 1, 1);
	const [r, g, b] = ctx.getImageData(0, 0, 1, 1).data;
	return `#${[r, g, b].map((v) => v.toString(16).padStart(2, '0')).join('')}`;
}

function mermaidTheme() {
	const probe = document.createElement('span');
	document.body.append(probe);
	const token = (expression) => {
		probe.style.color = expression;
		return resolve(getComputedStyle(probe).color);
	};
	const c = {
		ink: token('var(--book-ink)'), paper: token('var(--book-paper)'), card: token('var(--book-card)'),
		panel: token('var(--book-panel)'), line: token('var(--book-muted)'), green: token('var(--book-green)'),
		greenLow: token('color-mix(in oklab, var(--book-green) 16%, var(--book-paper))'), gold: token('var(--book-gold)'),
		onGold: token('oklch(0.2 0.04 87)'),
	};
	probe.remove();
	return {
		fontFamily: getComputedStyle(document.body).fontFamily,
		background: c.paper, primaryColor: c.card, primaryTextColor: c.ink, primaryBorderColor: c.line,
		secondaryColor: c.greenLow, secondaryTextColor: c.ink, secondaryBorderColor: c.green,
		tertiaryColor: c.panel, tertiaryTextColor: c.ink, tertiaryBorderColor: c.line,
		lineColor: c.line, textColor: c.ink, mainBkg: c.card, nodeBorder: c.line, clusterBkg: c.panel, clusterBorder: c.line,
		titleColor: c.ink, edgeLabelBackground: c.paper, noteBkgColor: c.gold, noteTextColor: c.onGold, noteBorderColor: c.gold,
		actorBkg: c.card, actorBorder: c.line, actorTextColor: c.ink, signalColor: c.ink, signalTextColor: c.ink,
		labelBoxBkgColor: c.card, labelBoxBorderColor: c.line, labelTextColor: c.ink,
		activationBkgColor: c.greenLow, activationBorderColor: c.green,
	};
}

async function drawDiagrams(blocks) {
	try {
		const { default: mermaid } = await import('mermaid');
		mermaid.initialize({ startOnLoad: false, securityLevel: 'strict', theme: 'base', themeVariables: mermaidTheme() });
		await mermaid.run({ nodes: blocks });
	} catch { /* The diagram's source stays readable if rendering fails. */ }
}

// A theme switch draws every diagram again from its source.
let watching = false;
function redrawOnThemeChange() {
	if (watching) return;
	watching = true;
	new MutationObserver(() => {
		const blocks = [...document.querySelectorAll('pre.mermaid[data-source]')];
		for (const block of blocks) {
			block.textContent = block.dataset.source;
			block.removeAttribute('data-processed');
		}
		if (blocks.length) drawDiagrams(blocks);
	}).observe(document.documentElement, { attributes: true, attributeFilter: ['data-theme'] });
}

async function diagrams(root) {
	const blocks = [...root.querySelectorAll('pre.mermaid:not([data-processed])')];
	if (!blocks.length) return;
	for (const block of blocks) block.dataset.source ??= block.textContent;
	redrawOnThemeChange();
	await drawDiagrams(blocks);
}

// An inline formula cannot wrap inside a long product or list, so on a phone
// it can run past the screen. Only a formula wider than its line becomes its
// own sideways scroll; every other formula keeps its normal inline flow.
// Whatever scrolls sideways can take the focus, so the arrow keys reach it.
// Blocks the browser is skipping have no size yet; each is fitted as it nears
// the screen.
const WIDE_BLOCKS = 'table, pre, .figure-frame, .katex-display, .katex-scroll';
const INLINE_MATH = '.katex:not(.katex-display .katex)';
const isLaidOut = (node) => node.checkVisibility?.({ contentVisibilityAuto: true }) ?? true;
function containWide(root) {
	const fit = (scope) => {
		const find = (selector) => [...(scope.matches(selector) ? [scope] : []), ...scope.querySelectorAll(selector)].filter(isLaidOut);
		const formulas = find(INLINE_MATH);
		for (const math of formulas) math.classList.remove('katex-scroll');
		const tooWide = formulas.filter((math) => {
			const line = math.closest('p, li, td, th, dd, blockquote, .sl-markdown-content');
			return line && math.getBoundingClientRect().width > line.getBoundingClientRect().width;
		});
		for (const math of tooWide) math.classList.add('katex-scroll');
		const boxes = find(WIDE_BLOCKS).map((box) => [box, box.scrollWidth > box.clientWidth + 1]);
		for (const [box, scrolls] of boxes) {
			if (scrolls) box.tabIndex = 0;
			else box.removeAttribute('tabindex');
		}
	};
	fit(root);
	root.addEventListener('contentvisibilityautostatechange', (event) => { if (!event.skipped) fit(event.target); });
	addEventListener('resize', () => fit(root), { passive: true });
}

// Code blocks bring their stylesheet and script inside the text. Each is loaded
// once: a second copy of the stylesheet restyles the whole page, and a script
// that came from a parsed page never runs until it is made again.
const assetURL = (node) => node.getAttribute('href') ?? node.getAttribute('src');
function adoptAssets(content) {
	const assets = 'link[rel="stylesheet"], script[src]';
	const loaded = new Set([...document.querySelectorAll(assets)].map(assetURL));
	for (const node of content.querySelectorAll(assets)) {
		node.remove();
		if (loaded.has(assetURL(node))) continue;
		loaded.add(assetURL(node));
		const copy = document.createElement(node.localName);
		for (const { name, value } of node.attributes) copy.setAttribute(name, value);
		document.head.append(copy);
	}
}

export function enhance(root) {
	containWide(root);
	diagrams(root);
	startExercises(root);
}

// ---------- continuous reading ----------

export function startReader({ course, lesson, isRead, markRead, onSection }) {
	const first = document.querySelector('.sl-markdown-content');
	if (!first) return;
	enhance(first);
	const chrome = startChrome();
	if (!course || !lesson) return;

	document.documentElement.classList.add('reader');
	const placeFor = (item) => placeOf(course, item.url);
	const sections = [{ lesson, node: first }];

	const bar = el('div', 'reading-progress');
	bar.setAttribute('aria-hidden', 'true');
	const fill = el('span');
	bar.append(fill);
	document.body.append(bar);

	const flow = el('div', 'reader-flow');
	first.after(flow);

	// The header covers the top of the page, so a section's end counts only
	// once it is on the visible part of the screen.
	const readObserver = new IntersectionObserver((entries) => {
		for (const entry of entries) {
			if (!entry.isIntersecting) continue;
			markRead(entry.target.dataset.key);
			contents?.refresh();
			readObserver.unobserve(entry.target);
		}
	}, { rootMargin: '-96px 0px 0px 0px' });
	const marker = (key) => {
		const node = el('div', 'read-marker');
		node.dataset.key = key;
		readObserver.observe(node);
		return node;
	};
	first.append(marker(lesson.key));

	let done = false;
	const nearEnd = new IntersectionObserver((entries) => {
		if (entries.some((e) => e.isIntersecting)) loadNext();
	}, { rootMargin: '0px 0px 1400px 0px' });
	const watchEnd = () => {
		nearEnd.disconnect();
		// Watch the end of the last section, not its start, or every section
		// would load at once.
		const markers = sections.at(-1).node.querySelectorAll('.read-marker');
		if (!done && markers.length) nearEnd.observe(markers[markers.length - 1]);
	};

	// One large step forward. The whole card is the control, and its arrow
	// points the way on the right.
	function nextCard({ href, eyebrow, title }) {
		done = true;
		nearEnd.disconnect();
		const card = el('a', 'next-card');
		card.href = href;
		const text = el('span');
		text.append(el('small', '', eyebrow), el('strong', '', title));
		card.append(text);
		card.insertAdjacentHTML('beforeend', icon('arrow-right'));
		flow.append(card);
	}
	function endChapter(next) {
		if (!next) { nextCard({ href: course.href, eyebrow: `End of ${course.title}`, title: 'Back to the contents' }); return; }
		nextCard({ href: next.url, eyebrow: `Next chapter · ${duration(next.minutes ?? 1)}`, title: next.chapterTitle });
		// The next chapter opens at once when the reader takes the step.
		const prefetch = el('link');
		prefetch.rel = 'prefetch';
		prefetch.href = next.url;
		document.head.append(prefetch);
	}

	async function append(next) {
		try {
			const response = await fetch(next.url);
			if (!response.ok) throw new Error(String(response.status));
			const doc = new DOMParser().parseFromString(await response.text(), 'text/html');
			const content = doc.querySelector('.sl-markdown-content');
			if (!content) throw new Error('no content');
			adoptAssets(content);
			const article = el('article', 'reader-section');
			article.dataset.key = next.key;
			const header = el('header', 'reader-section-header');
			const { unit, at, of } = positionOf(course, placeFor(next));
			header.append(el('h2', 'reader-title', next.title), el('p', 'lesson-meta', `${unit} ${at} of ${of} · ${duration(next.minutes ?? 1)}`));
			const body = el('div', 'sl-markdown-content');
			body.append(...[...content.childNodes].map((n) => document.importNode(n, true)));
			body.append(marker(next.key));
			article.append(header, body);
			flow.append(article);
			sections.push({ lesson: next, node: article });
			enhance(body);
		} catch {
			// Offline without a saved copy, or the page moved: link to it instead.
			nextCard({ href: next.url, eyebrow: 'Continue', title: next.title });
		}
	}
	// One load at a time. A second request waits for the first.
	let loading;
	function loadNext() {
		if (done) return undefined;
		loading ??= (async () => {
			const current = sections.at(-1).lesson;
			const { next } = placeFor(current);
			if (!next || next.chapter !== current.chapter) endChapter(next);
			else await append(next);
		})().finally(() => { loading = undefined; watchEnd(); });
		return loading;
	}

	// Move to a section, or to a heading inside it. A section of this chapter
	// that follows the last loaded one is loaded first; any other is a page.
	async function go(target, heading) {
		const find = () => sections.find((section) => section.lesson === target);
		if (!find() && placeFor(sections.at(-1).lesson).next === target && target.chapter === lesson.chapter) await loadNext();
		const section = find();
		if (!section) { location.assign(target.url); return; }
		const point = heading ?? section.node.querySelector('.reader-title') ?? document.querySelector('main h1');
		point.tabIndex = -1;
		point.focus({ preventScroll: true });
		const top = section.node === first && !heading ? 0 : point.getBoundingClientRect().top + scrollY - 88;
		scrollTo({ top, behavior: 'instant' });
		track(section);
		if (heading) history.replaceState(history.state, '', `${target.url}#${heading.id}`);
		chrome.reveal();
	}

	const contents = startContents({ course, sections, go, isRead });
	const showPlace = startSteps({ course, go });

	// The section whose top has passed the upper third of the screen is the
	// one being read: it owns the address bar, the title and the contents.
	let shown;
	let frame = 0;
	function track(chosen) {
		frame = 0;
		let active = chosen ?? sections[0];
		if (!chosen) for (const section of sections) if (section.node.getBoundingClientRect().top < innerHeight * 0.33) active = section;
		const changed = active.lesson !== shown;
		const place = placeFor(active.lesson);
		if (changed) {
			if (shown) {
				history.replaceState(history.state, '', active.lesson.url);
				document.title = document.title.replace(/^.*?( \| [^|]+)$/, `${active.lesson.title}$1`);
				onSection?.(active.lesson);
			}
			shown = active.lesson;
			showPlace(place);
		}
		contents?.follow(place, active.node, changed);
		const rect = active.node.getBoundingClientRect();
		const within = clamp(-rect.top / Math.max(1, rect.height - innerHeight));
		fill.style.transform = `scaleX(${clamp((place.position - 1 + within) / Math.max(1, place.chapter.length))})`;
	}
	const schedule = () => { frame ||= requestAnimationFrame(() => track()); };
	addEventListener('scroll', schedule, { passive: true });
	addEventListener('resize', schedule);
	track();
	watchEnd();
}
