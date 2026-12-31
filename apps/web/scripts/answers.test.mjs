import { test } from 'node:test';
import assert from 'node:assert/strict';
import { openAnswer } from './answers.mjs';

test('an answer under its summary becomes Markdown and keeps its indent', () => {
	assert.deepEqual(openAnswer('   <details><summary>Answer</summary>'), ['   <details><summary>Answer</summary>', '']);
	assert.deepEqual(openAnswer('   `bool` is an `int`.'), ['   `bool` is an `int`.']);
	assert.deepEqual(openAnswer('   </details>'), ['', '   </details>']);
});

test('an answer on one line is split into its three parts', () => {
	assert.deepEqual(openAnswer('  <details><summary>Answer</summary> It is **two**.</details>'), ['  <details><summary>Answer</summary>', '', '  It is **two**.', '', '  </details>']);
	assert.deepEqual(openAnswer('  Last words.</details>'), ['  Last words.', '', '  </details>']);
});

test('other lines are unchanged', () => {
	for (const line of ['', 'Text with <summary> in it', '<details>', '| a | b |']) assert.deepEqual(openAnswer(line), [line]);
});
