// Practice tables: the chapter says "cover the answer column". The page covers
// it, and the reader uncovers one answer at a time. Without this script the
// answers stay visible, so print, search and no-script readers lose nothing.
import { icon } from '../lib/icons.mjs';

function cover(cell) {
	if (cell.querySelector('.cover')) return;
	let answer = cell.querySelector('.answer');
	if (!answer) {
		answer = document.createElement('span');
		answer.className = 'answer';
		answer.tabIndex = -1;
		answer.append(...cell.childNodes);
	}
	answer.dataset.covered = '';
	const button = document.createElement('button');
	button.type = 'button';
	button.className = 'cover';
	button.innerHTML = icon('eye');
	button.setAttribute('aria-label', 'Show answer');
	button.addEventListener('click', () => {
		delete answer.dataset.covered;
		button.remove();
		answer.focus();
		sync(cell.closest('table'));
	});
	cell.append(button, answer);
}

function uncover(cell) {
	const answer = cell.querySelector('.answer');
	if (answer) delete answer.dataset.covered;
	cell.querySelector('.cover')?.remove();
}

const cells = (table) => [...table.querySelectorAll('tbody td:last-child')];
const covered = (table) => table.querySelector('.cover') !== null;

function sync(table) {
	const toggle = table.previousElementSibling?.querySelector('.practice-toggle');
	if (!toggle) return;
	const label = covered(table) ? 'Show all answers' : 'Hide all answers';
	toggle.innerHTML = icon(covered(table) ? 'eye' : 'eye-off');
	toggle.setAttribute('aria-label', label);
	toggle.title = label;
}

for (const table of document.querySelectorAll('table.practice')) {
	const bar = document.createElement('p');
	bar.className = 'practice-bar';
	const toggle = document.createElement('button');
	toggle.type = 'button';
	toggle.className = 'control practice-toggle';
	toggle.addEventListener('click', () => {
		const show = covered(table);
		for (const cell of cells(table)) (show ? uncover : cover)(cell);
		sync(table);
	});
	bar.append('Answers', toggle);
	table.before(bar);
	for (const cell of cells(table)) cover(cell);
	sync(table);
}
