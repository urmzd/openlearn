import { STORAGE_KEY, emptyState, validateState, mergeState, courseProgress } from '../lib/learning.mjs';
import { findPlace, sectionsOf } from '../lib/book-nav.mjs';
import { readPlaces, resumeLink } from '../lib/places.mjs';
import { startBars } from './bars.mjs';
import { markContents } from './front.mjs';
import { enhance, startReader } from './reader.mjs';
import { startConcepts, startGlossary } from './concepts.mjs';

startConcepts();
startGlossary();

startBars();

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
    const terms = row.dataset.words.toLocaleLowerCase().match(/[\p{L}\p{N}]+/gu) ?? [];
    row.hidden = !words.every((word) => terms.some((term) => term.startsWith(word)));
    if (!row.hidden) count++;
  }
  document.querySelector('#filter-count').textContent = `${count} ${count === 1 ? 'title' : 'titles'}`;
  for (const group of document.querySelectorAll('[data-shelf-group]')) group.hidden = !group.querySelector('[data-course]:not([hidden])');
  document.querySelector('#no-books').hidden = count !== 0;
});

async function init() {
  try {
    const response = await fetch('/app/catalog.json');
    if (!response.ok) throw new Error('Catalog unavailable');
    const library = await response.json();
    const lessons = new Map(library.courses.flatMap((course) => course.lessons.map((lesson) => [lesson.key, lesson])));
    const { course, lesson } = findPlace(library.courses, location.pathname, state.activeCourse);
    const opened = (item) => {
      state.lastOpened = { key: item.key, at: Date.now() };
      persist();
    };
    if (course) { state.activeCourse = course.id; persist(); }
    if (lesson) opened(lesson);
    const places = readPlaces(localStorage);
    const resume = lessons.get(state.lastOpened?.key);
    const card = document.querySelector('#continue-card');
    if (resume && card) {
      const kept = Object.keys(places).find((id) => places[id]?.url === resume.url);
      card.href = resumeLink(places, kept) ?? resume.url;
      document.querySelector('#continue-title').textContent = resume.title;
      const book = library.courses.find((item) => item.id === kept) ?? library.courses.find((item) => item.lessons.some((item) => item.key === resume.key));
      document.querySelector('#continue-book').textContent = book?.title ?? '';
      const cover = document.querySelector(`[data-course="${book?.id}"] .book-cover`)?.cloneNode(true);
      if (cover) {
        cover.setAttribute('aria-hidden', 'true');
        document.querySelector('#continue-cover').replaceChildren(cover);
      }
      card.hidden = false;
    }
    for (const book of library.courses) {
      const reading = courseProgress({ ...book, lessons: sectionsOf(book) }, state);
      if (!reading.next) continue;
      const { read, total } = courseProgress({ ...book, lessons: sectionsOf(book).filter((item) => !item.reference) }, state);
      if (read) for (const count of document.querySelectorAll(`[data-course-progress="${book.id}"]`)) { count.textContent = `${read} of ${total}${count.matches('.book-progress') ? '' : ' sections'} read`; count.dataset.started = ''; }
      for (const begin of document.querySelectorAll(`[data-begin="${book.id}"]`)) {
        const place = resumeLink(places, book.id);
        begin.href = place ?? reading.next.url;
        if (place || reading.read) begin.textContent = 'Continue reading';
      }
    }
    if (course?.href === location.pathname) markContents(course, state);
    startReader({ course, lesson,
      isRead: (key) => Boolean(state.entries[key]?.read),
      markRead: (key) => {
        if (state.entries[key]?.read) return;
        state.entries[key] = { bookmarked: false, note: '', ...state.entries[key], read: true, updatedAt: Date.now() };
        persist();
      }, onSection: opened,
    });
  } catch { enhance(document.querySelector('.sl-markdown-content') ?? document.createElement('div')); }
}
init();
