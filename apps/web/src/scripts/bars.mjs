// On a phone the page is the text: both bars leave as the reader moves down
// and return on a short move up. CSS applies this below 50rem only.

// `turn` is where the direction last changed. The page hides the bars soon and
// brings them back only on a deliberate move, so a resting thumb does nothing.
export function follow(state, y) {
	if (y === state.y) return state;
	const down = y > state.y;
	const turn = down === state.down ? state.turn : state.y;
	let away = state.away;
	if (y < 80) away = false;
	else if (down && y - turn > 12) away = true;
	else if (!down && turn - y > 24) away = false;
	return { y, turn, down, away };
}

const rest = (y) => ({ y, turn: y, down: false, away: false });
let state = rest(0);

// Safari scrolls past both ends and springs back. That is not the reader moving.
const position = () => Math.max(0, Math.min(scrollY, document.documentElement.scrollHeight - innerHeight));

export function startBars() {
	const root = document.documentElement;
	let frame = 0;
	state = rest(position());
	addEventListener('scroll', () => {
		frame ||= requestAnimationFrame(() => {
			frame = 0;
			state = follow(state, position());
			root.classList.toggle('bars-away', state.away);
		});
	}, { passive: true });
}

// After a jump the reader needs to see where they landed.
export function showBars() {
	state = rest(position());
	document.documentElement.classList.remove('bars-away');
}
