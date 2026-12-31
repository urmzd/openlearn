// The page is the text, like an e-reader. A tap on the page brings the controls
// and another tap sends them away. A mouse brings them near the top of the page.
// They leave when the reader moves down, and come back on a long move up.

// `turn` is where the direction last changed. Going back a few lines to read
// them again is not a request for controls.
export function follow(state, y) {
	if (y === state.y) return state;
	const down = y > state.y;
	const turn = down === state.down ? state.turn : state.y;
	let shown = state.shown;
	if (down && y - turn > 8) shown = false;
	else if (!down && turn - y > 160) shown = true;
	return { y, turn, down, shown };
}

const rest = (y, shown) => ({ y, turn: y, down: false, shown });
let state = rest(0, false);

// Safari scrolls past both ends and springs back. That is not the reader moving.
const position = () => Math.max(0, Math.min(scrollY, document.documentElement.scrollHeight - innerHeight));

function paint() {
	const { classList } = document.documentElement;
	classList.toggle('controls', state.shown);
	classList.toggle('at-top', state.y < 40);
}

// After a jump the reader needs to see where they landed.
export function showBars(shown = true) {
	state = rest(position(), shown);
	paint();
}

// While blocks above the reader change height, the browser scrolls to hold the
// place. That is not the reader moving either.
let held = false;
export function holdBars(on) { held = on; }

export function startBars() {
	let frame = 0;
	showBars(false);
	addEventListener('scroll', () => {
		frame ||= requestAnimationFrame(() => {
			frame = 0;
			state = held ? rest(position(), state.shown) : follow(state, position());
			paint();
		});
	}, { passive: true });

	// Safari on a phone sends a tap on plain text to the element it is in, and
	// not to the document, so the page's own frame listens.
	const page = document.querySelector('.main-frame');
	const touch = matchMedia('(pointer: coarse)');
	let closing = false;
	addEventListener('pointerdown', () => { closing = !!document.querySelector(':popover-open, dialog[open]'); }, { capture: true });
	// A click on the text is for selecting, so a mouse asks by going to the top.
	addEventListener('pointermove', (event) => {
		if (event.pointerType === 'mouse' && event.clientY < 72 && !state.shown) showBars();
	}, { passive: true });
	page?.addEventListener('click', (event) => {
		if (!touch.matches || event.defaultPrevented || closing) return;
		if (event.target.closest('a, button, input, label, summary, select, textarea, [role="button"]')) return;
		if (getSelection()?.toString()) return;
		showBars(!state.shown);
	});
}
