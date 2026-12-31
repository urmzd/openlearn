// The header and the reading bar step aside while the reader reads down the
// page and return as soon as they scroll back up. Next and Previous move one
// section, inside the loaded chapter when they can.
import { headingOf, positionOf } from '../lib/book.mjs';

// From here the chapter list fits beside the text. Below it, a phone held
// either way and an upright tablet use the reading bar. navigation.css and
// custom.css change at the same width.
export const WIDE = '(width >= 64rem)';

// Which way the page is moving, ignoring small wobbles of a finger.
export function scrollIntent({ y, anchor, hidden }) {
	if (y < 96) return { hidden: false, anchor: y };
	const moved = y - anchor;
	if (!hidden) return moved > 16 ? { hidden: true, anchor: y } : { hidden, anchor: Math.min(anchor, y) };
	return moved < -16 ? { hidden: false, anchor: y } : { hidden, anchor: Math.max(anchor, y) };
}

export function startChrome() {
	const root = document.documentElement;
	const wide = matchMedia(WIDE);
	let intent = { hidden: false, anchor: scrollY };
	function set(next) {
		intent = next;
		root.classList.toggle('is-reading', next.hidden && !wide.matches);
	}
	let frame = 0;
	addEventListener('scroll', () => {
		frame ||= requestAnimationFrame(() => { frame = 0; set(scrollIntent({ y: scrollY, ...intent })); });
	}, { passive: true });
	wide.addEventListener('change', () => set({ hidden: false, anchor: scrollY }));
	return { reveal: () => set({ hidden: false, anchor: scrollY }) };
}

export function startSteps({ course, go }) {
	// The header has the steps on a wide screen and the bar has them on a phone.
	const steps = [...document.querySelectorAll('.reader-steps')];
	const location = document.querySelector('.reading-location');
	const targets = {};
	for (const name of ['prev', 'next']) {
		for (const link of document.querySelectorAll(`.reader-steps .step-${name}`)) {
			link.addEventListener('click', (event) => {
				if (event.metaKey || event.ctrlKey || event.shiftKey || event.altKey || !targets[name]) return;
				event.preventDefault();
				go(targets[name]);
			});
		}
	}
	// Called when another section takes over the screen.
	return (place) => {
		const { prev, next } = place;
		Object.assign(targets, { prev, next });
		if (location) {
			const heading = headingOf(course, place);
			location.querySelector('small').textContent = heading.over;
			location.querySelector('strong').textContent = heading.title;
		}
		const { unit, at, of } = positionOf(course, place);
		for (const group of steps) {
			const [back, forward] = [group.querySelector('.step-prev'), group.querySelector('.step-next')];
			group.querySelector('.steps-position').replaceChildren(Object.assign(document.createElement('span'), { className: 'sr-only', textContent: `${unit} ` }), `${at} of ${of}`);
			back.href = prev?.url ?? course.href;
			back.setAttribute('aria-label', `Previous: ${prev?.title ?? course.title}`);
			forward.href = next?.url ?? course.href;
			forward.setAttribute('aria-label', next ? `Next: ${next.title}` : `Finish ${course.title}`);
			forward.querySelector('span').textContent = next ? 'Next' : 'Finish';
		}
	};
}
