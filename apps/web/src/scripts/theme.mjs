// The theme choice, shared by the library's button and the reading settings.
// Starlight's ThemeProvider reads the same key before the first paint. An
// empty choice follows the system setting.
const KEY = 'starlight-theme';
const root = document.documentElement;
const system = matchMedia('(prefers-color-scheme: dark)');
const listeners = new Set();

export function themeChoice() {
	try {
		const saved = localStorage.getItem(KEY);
		return saved === 'light' || saved === 'dark' ? saved : '';
	} catch { return ''; }
}
export const currentTheme = () => (root.dataset.theme === 'light' ? 'light' : 'dark');

function apply(theme) {
	root.dataset.theme = theme;
	// The browser's own bars take the page colour, also when the reader's
	// choice differs from the system setting.
	for (const meta of document.querySelectorAll('meta[name="theme-color"]')) meta.content = meta.dataset[theme];
	for (const listener of listeners) listener();
}
const resolve = (choice) => choice || (system.matches ? 'dark' : 'light');

export function chooseTheme(choice) {
	try {
		if (choice) localStorage.setItem(KEY, choice);
		else localStorage.removeItem(KEY);
	} catch { /* The choice lasts for this page only. */ }
	apply(resolve(choice));
}
export function onTheme(listener) { listeners.add(listener); listener(); }

system.addEventListener('change', () => { if (!themeChoice()) apply(resolve('')); });
apply(currentTheme());
