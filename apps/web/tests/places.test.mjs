import { test } from 'node:test';
import assert from 'node:assert/strict';
import { distanceTo, placeIn, readPlaces, resumeLink, savePlace } from '../src/lib/places.mjs';

const storage = (value) => ({ value, getItem() { return this.value ?? null; }, setItem(_, next) { this.value = next; } });

test('a place is the block at the top of the screen and how far into it', () => {
	const boxes = [{ top: -900, height: 300 }, { top: -136, height: 400 }, { top: 264, height: 100 }];
	assert.deepEqual(placeIn(boxes), { block: 1, share: 0.5 });
	assert.deepEqual(placeIn([{ top: 100, height: 50 }]), { block: 0, share: 0 }, 'the top of a section');
	assert.deepEqual(placeIn([{ top: -90, height: 0 }, { top: 10, height: 100 }]).block, 1, 'a hidden block is skipped');
});

test('the same place comes back when the text is larger', () => {
	assert.equal(distanceTo({ top: 1000, height: 400 }, 0.5), 1136);
	assert.equal(distanceTo({ top: 1000, height: 600 }, 0.5), 1236);
});

test('each book keeps its own place, and bad storage is no place', () => {
	const box = storage();
	savePlace(box, 'mathematics', { url: '/a/', block: 3, share: 0.2 });
	savePlace(box, 'systems', { url: '/b/', block: 1, share: 0 });
	assert.equal(resumeLink(readPlaces(box), 'mathematics'), '/a/#continue');
	assert.equal(resumeLink(readPlaces(box), 'systems'), '/b/#continue');
	assert.equal(resumeLink(readPlaces(box), 'other'), undefined);
	assert.deepEqual(readPlaces(storage('nonsense')), {});
	assert.equal(resumeLink({ x: { url: '//elsewhere.example/' } }, 'x'), undefined);
});
