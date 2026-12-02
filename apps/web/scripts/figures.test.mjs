import assert from 'node:assert/strict';
import test from 'node:test';
import { darkSibling, svgSize, themedFigures } from './figures.mjs';

const lookup = (target) => (target === 'figures/cost-line.svg'
	? { light: '/repo/m/figures/cost-line.svg', dark: '/repo/m/figures/cost-line-dark.svg', width: 518, height: 317 }
	: null);

test('a light SVG names its dark sibling; other files have none', () => {
	assert.equal(darkSibling('a/figures/x.svg'), 'a/figures/x-dark.svg');
	assert.equal(darkSibling('a/figures/x-dark.svg'), null);
	assert.equal(darkSibling('a/images/x.png'), null);
});

test('an image with a dark variant becomes one image per theme', () => {
	const html = themedFigures('![The line C(n) = 60 + 4n.](figures/cost-line.svg)', lookup);
	const tags = html.match(/<img\b[^>]*>/g);
	assert.equal(tags.length, 2);
	assert.equal(html, `<span class="figure-frame" style="--figure-w: 518px">${tags.join('')}</span>`, 'the two images in one frame sized to the figure');
	assert.match(tags[0], /class="figure-light" src="\/repo\/m\/figures\/cost-line\.svg"/);
	assert.match(tags[1], /class="figure-dark" src="\/repo\/m\/figures\/cost-line-dark\.svg"/);
	for (const tag of tags) {
		assert.match(tag, /alt="The line C\(n\) = 60 \+ 4n\."/, 'both keep the alt text');
		assert.match(tag, /width="518" height="317"/);
	}
});

test('an image without a dark variant stays Markdown', () => {
	const line = 'Before ![A diagram](diagrams/context.svg) and [a link](figures/cost-line.svg).';
	assert.equal(themedFigures(line, lookup), line);
});

test('alt text and titles are escaped for HTML attributes', () => {
	const html = themedFigures('![a < b & "c"](figures/cost-line.svg "Fig. 1")', lookup);
	assert.match(html, /alt="a &lt; b &amp; &quot;c&quot;"/);
	assert.match(html, /title="Fig\. 1"/);
	assert.doesNotMatch(html, /alt="[^"]*<|!\[/);
});

test('SVG point sizes convert to CSS pixels', () => {
	assert.deepEqual(svgSize('<?xml version="1.0"?>\n<svg xmlns="x" width="388.8pt" height="237.6pt" viewBox="0 0 388.8 237.6">'), { width: 518, height: 317 });
	assert.deepEqual(svgSize('<svg width="640" height="480">'), { width: 640, height: 480 });
	assert.deepEqual(svgSize('<svg viewBox="0 0 10 10">'), { width: 10, height: 10 });
	assert.deepEqual(svgSize('<svg xmlns="x" data-d2-version="0.7.1" preserveAspectRatio="xMinYMin meet" viewBox="0 0 1248 1103"><svg width="1248">'), { width: 1248, height: 1103 });
	assert.equal(svgSize('<svg xmlns="x">'), null);
});

test('alt text may hold brackets', () => {
	const lookup = () => ({ light: '/l.svg', dark: '/d.svg' });
	const html = themedFigures('![The array [1, 2, 3] and x[0, 1].](figures/strides.svg)', lookup);
	assert.match(html, /class="figure-light"/);
	assert.match(html, /alt="The array \[1, 2, 3\] and x\[0, 1\]\."/);
});
