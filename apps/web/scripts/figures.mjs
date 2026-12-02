// Figures with a dark variant.
//
// A lesson references only the light file, `![alt](figures/x.svg)`, so GitHub
// and the PDF show it as written. When `figures/x-dark.svg` is tracked beside
// it, the reader gets both images and the stylesheet shows one per theme
// (`img.figure-light` and `img.figure-dark` in src/styles/custom.css). Both
// keep the alt text; the hidden one is `display: none`, so a screen reader
// meets one image.

// Alt text may hold one level of brackets, as in "the array [1, 2, 3]".
const IMAGE = /!\[((?:[^\[\]]|\[[^\[\]]*\])*)\]\(([^)\s]+)(?:\s+"([^"]*)")?\)/g;

const escapeAttr = (s) => s.replace(/&/g, '&amp;').replace(/"/g, '&quot;').replace(/</g, '&lt;').replace(/>/g, '&gt;');

/** The dark variant's path for a light SVG, or null when the file cannot have one. */
export function darkSibling(file) {
	if (!/\.svg$/i.test(file) || /-dark\.svg$/i.test(file)) return null;
	return file.replace(/\.svg$/i, '-dark.svg');
}

/**
 * Width and height in CSS pixels from an SVG's root element, or null. A root
 * with only a viewBox (D2 writes one) takes its size from the viewBox, so the
 * reader never draws a diagram larger than it was laid out.
 */
export function svgSize(svg) {
	const root = svg.match(/<svg\b[^>]*>/i)?.[0] ?? '';
	const px = (name) => {
		const m = root.match(new RegExp(`\\s${name}="([\\d.]+)(pt|px)?"`));
		return m ? Math.round(Number(m[1]) * (m[2] === 'pt' ? 4 / 3 : 1)) : null;
	};
	const width = px('width');
	const height = px('height');
	if (width && height) return { width, height };
	const box = root.match(/\sviewBox="[-\d.]+[\s,]+[-\d.]+[\s,]+([\d.]+)[\s,]+([\d.]+)"/);
	return box ? { width: Math.round(Number(box[1])), height: Math.round(Number(box[2])) } : null;
}

/**
 * Replace each Markdown image that has a dark variant with two <img> tags.
 * `lookup(target)` returns `{ light, dark, width?, height? }` with the site
 * URLs of both files, or null to leave the image as written.
 */
export function themedFigures(line, lookup) {
	return line.replace(IMAGE, (whole, alt, target, title) => {
		const figure = lookup(target);
		if (!figure) return whole;
		const shared = [
			`alt="${escapeAttr(alt)}"`,
			...(title ? [`title="${escapeAttr(title)}"`] : []),
			...(figure.width && figure.height ? [`width="${figure.width}"`, `height="${figure.height}"`] : []),
			'loading="lazy"',
			'decoding="async"',
		].join(' ');
		const images = `<img class="figure-light" src="${escapeAttr(figure.light)}" ${shared} /><img class="figure-dark" src="${escapeAttr(figure.dark)}" ${shared} />`;
		// The frame lets a wide figure keep readable labels on a phone: it scrolls
		// sideways instead of shrinking below 60% of its laid-out width.
		return figure.width ? `<span class="figure-frame" style="--figure-w: ${figure.width}px">${images}</span>` : images;
	});
}
