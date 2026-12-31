import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs/promises';
import { createHash } from 'node:crypto';
import sharp from 'sharp';
import { pathToFileURL } from 'node:url';
import path from 'node:path';
const dist = process.env.OPENLEARN_DIST ? pathToFileURL(path.resolve(process.env.OPENLEARN_DIST) + path.sep) : new URL('../dist/', import.meta.url);
const read = (file) => fs.readFile(new URL(file, dist));
const json = async (file) => JSON.parse(await read(file));

test('the built app has a scoped install manifest and correctly sized icons', async () => {
  const manifest = await json('manifest.webmanifest');
  assert.equal(manifest.display, 'standalone'); assert.equal(manifest.scope, '/'); assert.equal(manifest.start_url, '/');
  for (const icon of manifest.icons) {
    const image = await sharp(await read(icon.src.slice(1))).metadata();
    assert.equal(`${image.width}x${image.height}`, icon.sizes);
    assert.match(icon.purpose, /maskable/);
  }
  const home = (await read('index.html')).toString();
  const library = await json('app/catalog.json');
  // Independent publications use the book's title; the full library uses the brand.
  const expectedTitle = library.courses.length === 1 ? library.courses[0].title : 'Openlearn';
  assert.equal(manifest.name, expectedTitle);
  assert.equal(library.title, expectedTitle);
  assert.ok(home.includes(expectedTitle.replaceAll('&', '&amp;')), `Home page must show ${expectedTitle}`);
  assert.doesNotMatch(home, /Supersource/);
  assert.match(home, /manifest.webmanifest/); assert.match(home, /Continue reading/); assert.match(home, /Find a book/);
  if (library.courses.some((course) => course.pdf)) assert.match(home, /Download [^"]+ PDF/);
  else assert.doesNotMatch(home, /aria-label="Download [^"]+ PDF/);
  assert.doesNotMatch(home, /Save offline|Export progress|Import progress/);
  assert.doesNotMatch(home, /update-banner|app-dock/);
});
test('every offline page and diagram matches the content manifest', async () => {
  const index = await json('app/offline.json'); const library = await json('app/catalog.json');
  assert.equal(Object.keys(index.courses).length, library.courses.length);
  for (const course of Object.values(index.courses)) for (const file of course.files) {
    assert.ok(file.url.startsWith('/') && !file.url.startsWith('//'));
    const content = await read(file.url.slice(1) + (file.url.endsWith('/') ? 'index.html' : ''));
    assert.equal(createHash('sha256').update(content).digest('hex'), file.hash, file.url);
  }
  const worker = (await read('sw.js')).toString();
  assert.ok(worker.includes(index.build)); assert.ok(!worker.includes('__OPENLEARN_'));
  assert.ok(worker.includes('/offline/')); assert.ok(worker.includes('skipWaiting'));
});

// Verify the public book surface, including chapters that are otherwise below the fold.
test('books provide ordered contents and only verified PDF downloads', async () => {
  const library = await json('app/catalog.json');
  const assets = JSON.parse(await fs.readFile(new URL('../release-assets.json', import.meta.url)));
  const published = new Set(assets.map((asset) => asset.url));
  for (const course of library.courses) {
    const html = (await read(course.href.slice(1) + 'index.html')).toString();
    for (const lesson of course.lessons) {
      const page = (await read(lesson.url.slice(1) + 'index.html')).toString();
      assert.doesNotMatch(page, /http-equiv="refresh"/i, lesson.url + ' must contain its lesson, not a redirect');
    }
    assert.doesNotMatch(html, /Save offline|data-download=/, course.title);
    if (course.pdf) {
      if (course.kind === 'language') {
        assert.equal(course.pdf, 'https://github.com/urmzd/openlearn/releases/latest/download/openlearn-' + course.id.slice(9) + '-guide.pdf');
      } else assert.ok(published.has(course.pdf), course.title);
      assert.ok(html.includes(course.pdf), course.title);
    }
    if (course.lessons.some((lesson) => /^Chapter [0-9]+:/.test(lesson.title))) {
      assert.match(html, /contents-chapter/, course.title);
      const rows = html.split('class="contents-chapter"').slice(1);
      for (const row of rows) assert.match(row, /^>\s*<div class="row-mark"[\s\S]*?<h[34][\s\S]*?class="chapter-size"/, `${course.title}: a chapter row is a mark, a title and a time`);
    }
  }
});

test('Systems Engineering keeps legacy links within one book', async (t) => {
  const library = await json('app/catalog.json');
  const book = library.courses.find((course) => course.id === 'systems');
  if (!book) { t.skip('Systems Engineering is outside this publication'); return; }
  assert.equal(book.title, 'Systems Engineering');
  assert.ok(!library.courses.some((course) => course.id === 'infrastructure'));
  assert.ok(book.lessons.some((lesson) => lesson.url === '/infrastructure/01-containers-kubernetes/' && lesson.title.startsWith('Chapter 10:')));
  assert.ok(book.lessons.some((lesson) => lesson.key === 'content/courses/systems/04-observability/README.md' && lesson.title.startsWith('Chapter 11:')));
  const previousHome = (await read('infrastructure/index.html')).toString();
  assert.match(previousHome, /url=\/systems\//i);
  const html = (await read('systems/index.html')).toString();
  assert.match(html, /Chapter 12|12\. Incident Response/);
  assert.match(html, /Appendix A/);
});

test('the library separates six books from guides and retains old home routes', async (t) => {
  const library = await json('app/catalog.json');
  if (library.courses.length === 1) { t.skip('independent publication'); return; }
  assert.equal(library.courses.filter((c) => c.kind === 'book').length, 6);
  assert.equal(library.courses.filter((c) => c.kind === 'field-guide').length, 5);
  assert.equal(library.courses.filter((c) => c.kind === 'reading-path').length, 2);
  for (const [old, current] of [['ml', 'ai-engineering'], ['courses/build-an-llm', 'ai-engineering'], ['software-craftsmanship', 'software-engineering'], ['algorithms', 'programming-and-algorithms'], ['math', 'mathematics']]) {
    assert.match((await read(`${old}/index.html`)).toString(), new RegExp(`url=/${current}/`, 'i'));
  }
  for (const id of ['ai-engineering', 'systems', 'software-engineering', 'programming-and-algorithms', 'mathematics']) {
    const book = library.courses.find((c) => c.id === id);
    assert.match(book.pdf, new RegExp(`/openlearn-${id}\\.pdf$`), 'a consolidated book links the PDF published under its own ID');
  }
  const ai = library.courses.find((c) => c.id === 'ai-engineering');
  assert.ok(ai.lessons.some((l) => l.url === '/ml/08-tinyllm/02-tokenizers/'));
  assert.match((await read('ai-engineering/index.html')).toString(), /Learning foundations/);
});

test('sections preview borrowed concepts and each book has a glossary', async () => {
  const library = await json('app/catalog.json');
  const pageOf = async (url) => (await read(url.slice(1) + 'index.html')).toString();
  let previews = 0;
  for (const course of library.courses) {
    for (const lesson of course.lessons.slice(0, 40)) {
      const html = await pageOf(lesson.url);
      for (const [, term] of html.matchAll(/<a class="term" data-term="([^"]+)"/g)) {
        assert.match(html, new RegExp(`data-concept="${term}"`), `${lesson.url}: ${term} has no definition on the page`);
        previews++;
      }
    }
  }
  assert.ok(previews > 0, 'some section links a borrowed concept');
  const glossaries = await Promise.all(library.courses.map((course) => pageOf(`${course.href}glossary/`).catch(() => '')));
  assert.ok(glossaries.some((html) => html.includes('id="glossary-filter"') && html.includes('Taught in')), 'a book has a glossary page');
});

// A lesson references figures/x.svg; the reader also publishes figures/x-dark.svg
// and shows one of the two per theme.
test('a figure with a dark variant is published once per theme', async (t) => {
  const library = await json('app/catalog.json');
  const book = library.courses.find((course) => course.id === 'mathematics');
  if (!book) { t.skip('Mathematics is outside this publication'); return; }
  let figures = 0;
  for (const lesson of book.lessons) {
    const page = (await read(lesson.url.slice(1) + 'index.html')).toString();
    const pairs = [...page.matchAll(/<img class="figure-light" src="([^"]+)" alt="([^"]*)"[^>]*><img class="figure-dark" src="([^"]+)" alt="([^"]*)"[^>]*>/g)];
    assert.equal((page.match(/class="figure-(?:light|dark)"/g) ?? []).length, 2 * pairs.length, lesson.url + ' has an unpaired figure');
    for (const [, light, alt, dark, darkAlt] of pairs) {
      assert.equal(dark, light.replace(/\.svg$/, '-dark.svg'), lesson.url);
      assert.ok(alt.length > 20, `${light} needs alt text that says what the figure shows`);
      assert.equal(darkAlt, alt, light);
      for (const file of [light, dark]) assert.match((await read(decodeURI(file).slice(1))).toString(), /<svg\b/, file);
      figures++;
    }
  }
  assert.ok(figures > 0, 'Mathematics has figures');
  const styles = (await Promise.all((await fs.readdir(new URL('_astro/', dist))).filter((name) => name.endsWith('.css')).map((name) => read(`_astro/${name}`)))).join('\n');
  assert.match(styles, /img\.figure-light\{display:none\}/, 'the light image is hidden on dark surfaces');
  assert.match(styles, /\[data-theme=["']?light["']?\] img\.figure-dark\{display:none\}/, 'the dark image is hidden on light surfaces');
});

test('the full shelf includes all language paths, practice tables and scripts', async (t) => {
  const library = await json('app/catalog.json');
  if (library.courses.length === 1) return t.skip('independent course build');
  const guides = library.courses.filter((course) => course.kind === 'language');
  assert.equal(guides.length, 7);
  for (const guide of guides) {
    assert.equal(guide.lessons.length, 12);
    const lesson = guide.lessons.find(({ url }) => url.endsWith('/work-and-business/'));
    const html = (await read(lesson.url.slice(1) + 'index.html')).toString();
    assert.match(html, /class="practice"/);
    assert.match(html, /figure-dark/);
    if (guide.id === 'language-tajik') {
      assert.match(html, /lang="tg"/);
      assert.match(html, /lang="fa" dir="rtl"/);
    }
  }
});

// These rules are in AGENTS.md. A page that breaks one fails here.
test('Next is the last control on the right of every section, and no page has a chevron', async () => {
  const library = await json('app/catalog.json');
  const chevron = /[‹›▸▾▶▼⌄]|<(?:path|polyline) (?:d|points)="(?:m6 9 6 6 6-6|m9 18 6-6-6-6|m15 18-6-6 6-6|m18 15-6-6-6 6|6 9 12 15 18 9|9 18 15 12 9 6)"/i;
  const last = (html) => [...html.matchAll(/<a [^>]*class="([^"]*)"/g)].at(-1)?.[1] ?? '';
  for (const course of library.courses) for (const lesson of course.lessons) {
    const page = (await read(lesson.url.slice(1) + 'index.html')).toString();
    const chrome = page.replace(/<div class="sl-markdown-content">[\s\S]*?<footer/, '');
    assert.doesNotMatch(chrome, chevron, lesson.url);
    if (lesson.url === course.href) continue;
    const bar = page.match(/<nav id="reader-bar"[\s\S]*?<\/nav>/)?.[0] ?? '';
    const header = page.match(/<div class="masthead"[\s\S]*?<\/header>/)?.[0] ?? '';
    assert.match(last(bar), /step-next/, `${lesson.url}: Next closes the reading bar`);
    assert.match(last(header), /step-next/, `${lesson.url}: Next closes the header`);
    assert.doesNotMatch(chrome, /<nav id="reader-bar"[\s\S]*step-next[\s\S]*step-prev/, lesson.url);
  }
  const styles = await fs.readFile(new URL('../src/styles/navigation.css', import.meta.url), 'utf8');
  assert.doesNotMatch(styles, /row-reverse|[{;]\s*order:/, 'the order on screen is the order in the page');
});
