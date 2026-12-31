import { STORAGE_KEY, emptyState, validateState, mergeState, courseProgress } from '../lib/learning.mjs';
import { duration, findCourse, placeOf, readingOf, sectionsOf } from '../lib/book.mjs';
import { chapterRows } from '../lib/contents.mjs';
import { icon } from '../lib/icons.mjs';
import { enhance, startReader } from './reader.mjs';
import { startConcepts, startGlossary } from './concepts.mjs';
import { startSearch } from './search.mjs';
import { startSettings } from './settings.mjs';
import './theme.mjs';

startConcepts();
startGlossary();
startSettings();
startSearch();

let state = emptyState();
try {
  const saved = localStorage.getItem(STORAGE_KEY);
  if (saved) state = validateState(JSON.parse(saved));
} catch { /* Reading remains available when device storage is unavailable. */ }
function persist() {
  try {
    const saved = localStorage.getItem(STORAGE_KEY);
    if (saved) state = mergeState(validateState(JSON.parse(saved)), state);
    localStorage.setItem(STORAGE_KEY, JSON.stringify(state));
  } catch { /* Reading does not depend on saving progress. */ }
}

// A small, local title/subject filter complements full-text search in the header.
const filter = document.querySelector('#book-filter');
filter?.addEventListener('input', () => {
  const words = filter.value.toLocaleLowerCase().match(/[\p{L}\p{N}]+/gu) ?? [];
  let count = 0;
  for (const row of document.querySelectorAll('#book-list [data-course]')) {
    const terms = row.querySelector('.book-link').textContent.toLocaleLowerCase().match(/[\p{L}\p{N}]+/gu) ?? [];
    row.hidden = !words.every((word) => terms.some((term) => term.startsWith(word)));
    if (!row.hidden) count++;
  }
  document.querySelector('#filter-count').textContent = `${count} ${count === 1 ? 'title' : 'titles'}`;
  for (const group of document.querySelectorAll('[data-shelf-group]')) group.hidden = !group.querySelector('[data-course]:not([hidden])');
  document.querySelector('#no-books').hidden = count !== 0;
  // The shelf links would point at hidden shelves while the list is filtered.
  document.querySelector('.shelf-jump')?.toggleAttribute('hidden', words.length > 0);
});

const isRead = (key) => Boolean(state.entries[key]?.read);
const progressOf = (course) => courseProgress({ ...course, lessons: readingOf(course) }, state);

// The library: how far each started book has been read.
function markShelf(library) {
  for (const book of library.courses) {
    const card = document.querySelector(`.book[data-course="${book.id}"]`);
    const { read, total } = progressOf(book);
    if (!card || !read) continue;
    card.querySelector('.book-size').textContent = `${read} of ${total} sections read`;
    const bar = card.querySelector('.book-progress');
    bar.firstElementChild.style.inlineSize = `${Math.max(2, (100 * read) / total)}%`;
    bar.hidden = false;
  }
}

// A book's front page: where to go next and what has been read.
function markFrontPage(course) {
  const { read, total, next } = progressOf(course);
  const started = read > 0 || sectionsOf(course).some((item) => item.key === state.lastOpened?.key);
  if (started && next) {
    for (const begin of document.querySelectorAll(`[data-begin="${course.id}"]`)) {
      begin.href = next.url;
      const label = begin.querySelector('span') ?? begin;
      label.textContent = label === begin ? 'Continue reading' : 'Continue';
    }
    const upNext = document.querySelector(`[data-upnext="${course.id}"]`);
    if (upNext) {
      upNext.querySelector('small').textContent = `${next.chapterTitle} · ${duration(next.minutes ?? 1)}`;
      upNext.querySelector('strong').textContent = next.title;
    }
  }
  const size = document.querySelector(`[data-course-progress="${course.id}"]`);
  if (size && read) size.textContent = `${read} of ${total} sections read`;
  const byURL = new Map(sectionsOf(course).map((item) => [item.url, item]));
  for (const chapter of document.querySelectorAll('.contents-chapter')) {
    const links = [...chapter.querySelectorAll('a[href]')].filter((link) => byURL.has(link.pathname));
    const finished = links.filter((link) => isRead(byURL.get(link.pathname).key));
    const done = finished.length;
    // The first link names the whole chapter, so its mark waits for every section.
    for (const link of finished) if (link !== links[0] || done === links.length) link.classList.add('is-read');
    if (done === links.length) {
      const mark = chapter.querySelector('.row-mark');
      mark.classList.add('is-read');
      mark.innerHTML = icon('check');
    }
    if (done) chapter.querySelector('.chapter-size').textContent = done === links.length ? 'Read' : `${done} of ${links.length} read`;
  }
  const rail = document.querySelector('#chapter-rail .contents-rows');
  if (rail) rail.innerHTML = chapterRows({ course, isRead });
}

function showResume(library) {
  const card = document.querySelector('#continue-card');
  const last = library.courses.flatMap((course) => course.lessons).find((item) => item.key === state.lastOpened?.key);
  if (!card || !last) return;
  const course = findCourse(library, last.url, state.activeCourse);
  // A finished section leads to the next one, not back to its own end.
  const next = isRead(last.key) ? placeOf(course, last.url).next ?? last : last;
  card.href = next.url;
  try {
    const section = localStorage.getItem('openlearn-reading-section');
    if (section?.startsWith(next.url + '#')) card.href = section;
  } catch { /* The lesson URL still works without storage. */ }
  document.querySelector('#continue-title').textContent = next.title;
  document.querySelector('#continue-book').textContent = `${course.title} · ${duration(next.minutes ?? 1)}`;
  card.hidden = false;
}

async function init() {
  try {
    const response = await fetch('/app/catalog.json');
    if (!response.ok) throw new Error('Catalog unavailable');
    const library = await response.json();
    const course = findCourse(library, location.pathname, state.activeCourse);
    const { lesson } = course ? placeOf(course, location.pathname) : {};
    const opened = (item) => {
      state.lastOpened = { key: item.key, at: Date.now() };
      persist();
    };
    if (course) { state.activeCourse = course.id; persist(); }
    if (lesson) opened(lesson);
    showResume(library);
    markShelf(library);
    if (course && !lesson) markFrontPage(course);
    startReader({ course, lesson, isRead,
      markRead: (key) => {
        if (isRead(key)) return;
        state.entries[key] = { bookmarked: false, note: '', ...state.entries[key], read: true, updatedAt: Date.now() };
        persist();
      }, onSection: opened,
    });
  } catch { enhance(document.querySelector('.sl-markdown-content') ?? document.createElement('div')); }
}
init();
