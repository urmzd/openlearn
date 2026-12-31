// Reading settings: text size, typeface and theme. The first two are saved
// under one key, which the inline script in Head.astro applies before paint.
import { SCALES, nextScale } from '../lib/text-size.mjs';
import { startSheet } from './sheet.mjs';
import { chooseTheme, onTheme, themeChoice } from './theme.mjs';

const KEY = 'openlearn-reading';

export function startSettings() {
	const sheet = document.querySelector('#reading-settings');
	const toggle = document.querySelector('.settings-toggle');
	if (!sheet || !toggle) return;
	startSheet(sheet);
	const root = document.documentElement;
	let choice = { scale: 1, face: 'serif' };
	try {
		const saved = JSON.parse(localStorage.getItem(KEY) ?? '{}');
		if (SCALES.includes(saved.scale)) choice.scale = saved.scale;
		if (saved.face === 'sans') choice.face = 'sans';
	} catch { /* The defaults remain. */ }

	const size = sheet.querySelector('#text-size');
	const steps = sheet.querySelectorAll('[data-size]');
	const press = (buttons, chosen) => { for (const button of buttons) button.setAttribute('aria-pressed', String(chosen(button))); };
	function show() {
		size.textContent = `${Math.round(choice.scale * 100)}%`;
		for (const button of steps) button.disabled = nextScale(choice.scale, Number(button.dataset.size)) === choice.scale;
		press(sheet.querySelectorAll('[data-face]'), (button) => button.dataset.face === choice.face);
		press(sheet.querySelectorAll('[data-theme-choice]'), (button) => button.dataset.themeChoice === themeChoice());
	}
	// Larger text moves everything below it. Hold the line being read in place.
	function keepPlace(change) {
		const line = [...document.querySelectorAll('.sl-markdown-content > *')].find((node) => node.getBoundingClientRect().bottom > 80);
		const before = line?.getBoundingClientRect().top;
		change();
		if (line && scrollY > 80) scrollBy({ top: line.getBoundingClientRect().top - before, behavior: 'instant' });
	}
	function choose(next) {
		choice = { ...choice, ...next };
		keepPlace(() => {
			root.style.setProperty('--reader-scale', choice.scale);
			if (choice.face === 'sans') root.dataset.face = 'sans';
			else delete root.dataset.face;
		});
		try { localStorage.setItem(KEY, JSON.stringify(choice)); } catch { /* The choice lasts for this page only. */ }
		show();
	}
	for (const button of steps) button.addEventListener('click', () => choose({ scale: nextScale(choice.scale, Number(button.dataset.size)) }));
	for (const button of sheet.querySelectorAll('[data-face]')) button.addEventListener('click', () => choose({ face: button.dataset.face }));
	for (const button of sheet.querySelectorAll('[data-theme-choice]')) button.addEventListener('click', () => { chooseTheme(button.dataset.themeChoice); show(); });
	toggle.addEventListener('click', () => { sheet.showModal(); show(); });
	onTheme(show);
}
