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
  assert.match(home, /manifest.webmanifest/); assert.match(home, /Continue reading/); assert.match(home, /Search titles, chapters and text/);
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
test('books provide ordered contents and link their PDF in the latest release', async () => {
  const library = await json('app/catalog.json');
  const published = new Set((await fs.readFile(new URL('../../../sr.yaml', import.meta.url), 'utf8')).match(/openlearn-[a-z-]+\.pdf/g));
  for (const course of library.courses) {
    const html = (await read(course.href.slice(1) + 'index.html')).toString();
    for (const lesson of course.lessons) {
      const page = (await read(lesson.url.slice(1) + 'index.html')).toString();
      assert.doesNotMatch(page, /http-equiv="refresh"/i, lesson.url + ' must contain its lesson, not a redirect');
    }
    assert.doesNotMatch(html, /Save offline|data-download=/, course.title);
    const file = course.kind === 'language' ? `openlearn-${course.id.slice(9)}-guide.pdf` : `openlearn-${course.id}.pdf`;
    assert.equal(course.pdf, published.has(file) ? `https://github.com/urmzd/openlearn/releases/latest/download/${file}` : undefined, course.title);
    if (course.pdf) assert.ok(html.includes(course.pdf), course.title);
    assert.doesNotMatch(html, /releases\/download\/v/, course.title + ' must not link a file of one fixed release');
    if (course.lessons.some((lesson) => /^Chapter [0-9]+:/.test(lesson.title))) {
      assert.match(html, /contents-chapter/, course.title);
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
  assert.ok(!glossaries.some((html) => html.includes('Concepts from other sections')), 'and does not send readers to a list that the page hides');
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

test('a section has Previous and Next without a script, and a book counts its sections once', async () => {
  const library = await json('app/catalog.json');
  const home = (await read('index.html')).toString();
  for (const course of library.courses) {
    const sections = course.lessons.filter((lesson) => lesson.url !== course.href);
    const count = sections.filter((lesson) => !lesson.reference).length;
    const front = (await read(course.href.slice(1) + 'index.html')).toString();
    assert.match(front, new RegExp(`data-course-progress="${course.id}"[^>]*>${count} sections<`), course.title);
    assert.match(home, new RegExp(`class="book-size" data-course-progress="${course.id}"[^>]*>\\d+ chapters?<`), course.title);
    // A shared section is built under one of its books. Take one that is not shared.
    const index = sections.findIndex((lesson, i) => i && sections[i + 1] && library.courses.filter((item) => item.lessons.some(({ url }) => url === lesson.url)).length === 1);
    if (index < 0) continue;
    const page = (await read(sections[index].url.slice(1) + 'index.html')).toString();
    const bar = page.slice(page.indexOf('class="reader-bar"'));
    const prev = bar.indexOf(`href="${sections[index - 1].url}"`);
    const next = bar.indexOf(`href="${sections[index + 1].url}"`);
    assert.ok(prev > 0 && next > prev, `${sections[index].url}: Previous, then Next`);
    assert.doesNotMatch(page, /sl-menu-button|mobile-starlight-toc|chapter-rail/, 'there is one navigation system');
    assert.equal(page.match(/type="search"/g).length, 1, 'and one search');
  }
});

test('search does not quote TeX source', async (t) => {
  const library = await json('app/catalog.json');
  const book = library.courses.find((course) => course.id === 'mathematics');
  if (!book) { t.skip('Mathematics is outside this publication'); return; }
  let formulas = 0;
  for (const lesson of book.lessons) {
    const page = (await read(lesson.url.slice(1) + 'index.html')).toString();
    for (const [tag] of page.matchAll(/<span class="katex-mathml"[^>]*>/g)) { formulas++; if (!/<span class="katex-display" data-pagefind-ignore/.test(page)) assert.match(tag, /data-pagefind-ignore="all"/, lesson.url); }
  }
  assert.ok(formulas > 0, 'Mathematics has formulas');
});

test('answers are Markdown: no page shows its marks', async () => {
  const library = await json('app/catalog.json');
  const urls = new Set(library.courses.flatMap((course) => course.lessons.map((lesson) => lesson.url)));
  for (const url of urls) {
    const html = (await read(url.slice(1) + 'index.html')).toString();
    for (const [, body] of html.matchAll(/<details>([\s\S]*?)<\/details>/g)) {
      const text = body.replace(/<(pre|code|script|annotation)[^>]*>[\s\S]*?<\/\1>/g, '').replace(/<[^>]+>/g, '');
      assert.doesNotMatch(text, /`[^`\n]+`|\*\*[^*\n]+\*\*/, url);
    }
  }
});

test('every title is a cover: its own picture, with the title as text', async () => {
  const library = await json('app/catalog.json');
  const home = (await read('index.html')).toString();
  const seen = new Set();
  for (const course of library.courses) {
    const row = home.slice(home.indexOf(`data-course="${course.id}"`)).split('</li>')[0];
    const picture = row.match(/<img src="([^"]+)"/)?.[1];
    assert.match(row, /<source[^>]+type="image\/avif"/, `${course.title}: a phone gets the small format`);
    assert.ok(picture, `${course.title} has no cover. Add one with design/covers/README.md`);
    assert.ok(!seen.has(picture), `${course.title} shares a cover`);
    seen.add(picture);
    assert.ok(row.includes(`<span class="book-cover-title">${course.title.replaceAll('&', '&amp;')}</span>`), course.title);
  }
});

test('there is one search: on the shelf, and in a dialog everywhere else', async () => {
  const library = await json('app/catalog.json');
  const home = (await read('index.html')).toString();
  assert.equal(home.match(/type="search"/g).length, 1, 'the shelf has one search field');
  assert.doesNotMatch(home, /search-button/, 'and no second one in the header');
  const page = (await read(library.courses[0].lessons.at(-1).url.slice(1) + 'index.html')).toString();
  assert.match(page, /class="search-dialog"/);
  assert.doesNotMatch(page, /<site-search/);
  const covers = await json('app/covers.json');
  for (const course of library.courses) assert.ok(covers[course.id], `${course.title} has no picture for search results`);
  assert.match((await read('pagefind/pagefind.js')).toString(), /debouncedSearch/, 'the text index is published');
});

test('a phone downloads little for the shelf, and a book asks for its typeface first', async () => {
  const library = await json('app/catalog.json');
  const home = (await read('index.html')).toString();
  let total = 0;
  for (const [, set] of home.matchAll(/<source srcset="([^"]+)"[^>]*type="image\/avif"/g)) {
    const file = set.split(', ').find((entry) => entry.endsWith(' 360w'))?.split(' ')[0];
    const bytes = (await read(file.slice(1))).length;
    assert.ok(bytes < 45_000, `${file} is ${Math.round(bytes / 1024)} KB`);
    total += bytes;
  }
  assert.ok(total > 0 && total < library.courses.length * 32_000, `the covers weigh ${Math.round(total / 1024)} KB on a phone`);
  const page = (await read(library.courses[0].lessons.at(-1).url.slice(1) + 'index.html')).toString();
  const face = page.match(/<link rel="preload" href="([^"]*source-serif[^"]*)"/)?.[1];
  assert.ok(face, 'a book page preloads the book face');
  const styles = (await Promise.all((await fs.readdir(new URL('_astro/', dist))).filter((name) => name.endsWith('.css')).map((name) => read(`_astro/${name}`)))).join('');
  assert.ok(styles.includes(face.split('/').at(-1)), 'and it is the file that the stylesheet uses');
});

test('an address that leads nowhere shows the way back', async () => {
  const page = (await read('404.html')).toString();
  assert.match(page, /<a class="primary" href="\/">Go to the library<\/a>/);
  assert.doesNotMatch(page, /search bar/, 'and names only what the page has');
});
