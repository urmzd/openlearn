import { holdBars } from './bars.mjs';
import { fitWide } from './wide.mjs';

// A chapter of mathematics holds ten thousand elements, and a new text size or
// theme restyles them all: a second on a slow phone. The blocks far from the
// screen wait, at the height they have, and follow in small steps. Afterwards
// the page is whole again, so links, Back and the saved place see no difference.
const canWait = globalThis.CSS?.supports('content-visibility: auto');
// Safari before 27 does not hold the reader's place while blocks above change,
// so there only the blocks below wait.
const holdsPlace = globalThis.CSS?.supports('overflow-anchor: auto');
// In screens of text: how far around the reader changes at once, and how much
// each later step covers.
const NEAR = .25;
const STEP = 3;
let waiting = [];
let timer = 0;

export function canFollow(box, screen, holds) {
	if (!box.height) return false;
	return box.top > (1 + NEAR) * screen || (holds && box.bottom < -NEAR * screen);
}

export function restyle(change) {
	if (!canWait) return change();
	clearTimeout(timer);
	const far = [...document.querySelectorAll('.sl-markdown-content > *')]
		.map((block) => ({ block, box: block.getBoundingClientRect() }))
		.filter(({ box }) => canFollow(box, innerHeight, holdsPlace));
	for (const { block, box } of far) {
		block.style.containIntrinsicSize = `auto ${box.height}px`;
		block.style.contentVisibility = 'hidden';
	}
	// The nearest go first.
	const distance = ({ box }) => Math.max(-box.bottom, box.top);
	far.sort((a, b) => distance(a) - distance(b));
	// A second tap can come while blocks still wait, and the reader may have
	// moved to one of them.
	const now = waiting.filter(({ block }) => !far.some((item) => item.block === block));
	waiting = far;
	change();
	release(now);
	holdBars(true);
	timer = setTimeout(() => {
		// The change is on the screen. From here a block that the reader reaches
		// early shows at once.
		for (const { block } of waiting) block.style.contentVisibility = 'auto';
		follow();
	}, 120);
}

function release(items) {
	for (const { block } of items) {
		block.style.removeProperty('content-visibility');
		block.style.removeProperty('contain-intrinsic-size');
	}
	for (const { block } of items) fitWide(block);
}

function follow() {
	const next = [];
	for (let room = STEP * innerHeight; waiting.length && room > 0;) {
		next.push(waiting.shift());
		room -= next.at(-1).box.height;
	}
	release(next);
	timer = waiting.length ? setTimeout(follow, 30) : setTimeout(() => holdBars(false), 200);
}
