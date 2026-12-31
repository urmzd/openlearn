import library from '../generated/library.json';
import { findCourse, placeOf } from './book.mjs';

// The book a page belongs to, and its place in that book.
export function bookPage(pathname: string) {
	const course = findCourse(library, pathname);
	return { course, ...(course ? placeOf(course, pathname) : { sections: [], chapter: [], position: 0 }) };
}
