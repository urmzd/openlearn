// A panel that rises from the bottom of a phone, where a thumb reaches it.
// It closes with its button, a press outside it, Escape or a downward drag.
export function startSheet(sheet) {
	sheet.querySelector('.sheet-close').addEventListener('click', () => sheet.close());
	sheet.addEventListener('click', (event) => {
		if (event.target !== sheet) return;
		const box = sheet.getBoundingClientRect();
		const inside = event.clientX >= box.left && event.clientX <= box.right && event.clientY >= box.top && event.clientY <= box.bottom;
		if (!inside) sheet.close();
	});

	const handle = sheet.querySelector('.sheet-handle');
	let startY;
	const settle = () => { startY = undefined; sheet.style.removeProperty('translate'); sheet.classList.remove('is-dragged'); };
	handle.addEventListener('pointerdown', (event) => {
		if (event.target.closest('button')) return;
		startY = event.clientY;
		handle.setPointerCapture(event.pointerId);
		sheet.classList.add('is-dragged');
	});
	handle.addEventListener('pointermove', (event) => {
		if (startY !== undefined) sheet.style.translate = `0 ${Math.max(0, event.clientY - startY)}px`;
	});
	handle.addEventListener('pointerup', (event) => {
		const far = startY !== undefined && event.clientY - startY > 60;
		settle();
		if (far) sheet.close();
	});
	handle.addEventListener('pointercancel', settle);
}
