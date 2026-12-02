# Storybook

A component inside an application is hard to look at properly. To see the booking button in its loading state you must sign in, pick a practitioner, choose a time, press the button, and watch closely for the 800 milliseconds before the state disappears. To see its error state you must also arrange for the server to fail. So the states that are hardest to reach are the ones nobody looks at, and they are the ones that ship broken.

A component workshop solves this by rendering each component alone, outside the application, in each state on demand. Storybook is the most widely used workshop for web components. This chapter uses it to turn the state matrix from Chapter 5 into code: one story per cell, every state visible on one page, and each story usable as a test.

> **Learning objectives**
> - Explain what a story is and why a component should be developed in isolation.
> - Write stories that cover a component's variants and states, using args.
> - Supply the context a component needs with decorators and mocked data.
> - Turn a story into an interaction test with a play function, and generate documentation from stories.

## Before you begin

You should have a component and its props from [Design Systems](../08-design-systems/README.md#exercise), and the state matrix from [States, Flows, and Words](../05-states-flows-and-words/README.md#the-state-matrix). This chapter assumes React with Vite and TypeScript. The primary reference is the [Storybook documentation](https://storybook.js.org/docs) (free).

The examples follow Storybook 11 and its current story format, checked against the documentation on December 1, 2026. Storybook changes its file format between major versions. Older projects use an earlier format in which a file exports a `meta` object by default and each story as a plain object. The ideas in this chapter are the same in both; check the documentation for the version you have installed before copying code.

## A story is one state

A **story** is a named example of a component in one specific state, defined in code. "Primary button, loading" is a story. "Slot list, no times this week" is a story. Storybook collects the stories, renders each in an isolated frame, and lists them in a sidebar grouped by component.

That definition makes a story three things at once:

- **A development environment.** You build the loading state while looking at the loading state, with no application around it.
- **Documentation.** The list of stories is the list of what the component can do, and it cannot go out of date without a story breaking.
- **A test case.** Each story is a known input with a rendered output that can be checked.

![One state matrix cell becomes the story Slot list, no times this week, which is a development environment, documentation and a test case for smoke, interaction, accessibility and visual checks.](diagrams/story-uses.svg)

The discipline this imposes is **isolation**: a component must render from its inputs alone. If the booking button only works when a global store, a router, and a signed-in session exist, you will find out when you try to write its first story. That discovery is a benefit. A component that cannot be rendered alone cannot be reused or tested alone either.

## Writing stories

Install Storybook in an existing project with `npm create storybook@latest`. It adds a `.storybook` folder with two configuration files and a script to run the workshop.

The preview configuration is where addons and global settings are declared:

```ts
// .storybook/preview.ts
import { definePreview } from '@storybook/react-vite';
import addonA11y from '@storybook/addon-a11y';
import '../src/tokens.css';

export default definePreview({
  addons: [addonA11y()],
  parameters: {
    a11y: { test: 'error' },
  },
});
```

Importing `tokens.css` here matters. It loads the generated custom properties from [Design Systems](../08-design-systems/README.md#the-file-format), so every story renders with the real tokens.

A story file sits beside its component:

```tsx
// src/components/Button.stories.tsx
import preview from '../../.storybook/preview';
import { fn } from 'storybook/test';
import { Button } from './Button';

const meta = preview.meta({
  component: Button,
  args: {
    children: 'Book this time',
    onClick: fn(),
  },
});

export const Primary = meta.story({
  args: { variant: 'primary' },
});

export const Secondary = meta.story({
  args: { variant: 'secondary' },
});

export const Danger = meta.story({
  args: { variant: 'danger', children: 'Cancel appointment' },
});

export const Loading = meta.story({
  args: { variant: 'primary', loading: true },
});

export const Disabled = meta.story({
  args: { variant: 'primary', disabled: true },
});

export const LongLabel = meta.story({
  args: { children: 'Book this time with Dr Annabelle Featherstonehaugh-Okafor' },
});
```

Three ideas carry the file.

**Meta** describes the component and the defaults shared by all of its stories. Here every story gets a label and a mock click handler unless it overrides them.

**Args** are the inputs passed to the component for one story; for a React component they are its props. Storybook shows them in a Controls panel where they can be changed live, which lets a designer or a product manager explore a component without writing code. `fn()` creates a mock function that records its calls, so a test can check that a press reached the handler.

**Each exported story is one cell of the state matrix.** The last story, `LongLabel`, is the partial state from [States, Flows, and Words](../05-states-flows-and-words/README.md#the-five-states-of-a-screen). It exists to answer a question the ideal mockup never asks: what does the button do when its text does not fit?

### Which stories to write

Write a story for every state a person can see and for every input that could break the layout. A workable checklist for one component:

| Kind | Stories |
|---|---|
| Variants | One for each named variant |
| Interactive states | Loading, disabled; focus and hover where they need review |
| Content extremes | Longest realistic text, shortest, missing optional content |
| Data states (for components that show data) | Empty, loading, one item, many items, error |
| Themes and layout | Dark theme, narrow width, right-to-left if the product supports it |

Do not write a story for every combination of props. Twelve stories that each show a meaningful state are better than sixty that show the product of four props. The measure is the state matrix: every cell has a story, and every story maps to a cell.

## Context: decorators and mocks

Real components depend on things outside themselves: a theme, a width, a data request. Stories supply these explicitly.

A **decorator** wraps a story in extra markup or a provider. A typical use is to give a component the container it will have in the product:

```tsx
export const InNarrowColumn = meta.story({
  args: { children: 'Book this time' },
  decorators: [
    (Story) => (
      <div style={{ width: 280 }}>
        <Story />
      </div>
    ),
  ],
});
```

Decorators can be set for one story, for all stories of a component in its meta, or for every story in the preview configuration. A theme switch belongs in the preview, so that any story can be viewed in the light and dark themes.

Components that fetch data need the request **mocked**, so that the story controls what comes back. The clean way is to keep fetching out of the visual component: a `SlotList` receives `slots`, `status`, and `onSelect` as props, and a separate container component fetches and passes them down. Then the five data states are five stories that differ only in args:

```tsx
// src/components/SlotList.stories.tsx
import preview from '../../.storybook/preview';
import { fn } from 'storybook/test';
import { SlotList } from './SlotList';
import { oneDay, busyWeek } from './SlotList.fixtures';

const meta = preview.meta({
  component: SlotList,
  args: { onSelect: fn(), onRetry: fn() },
});

export const Ideal = meta.story({ args: { status: 'ready', days: busyWeek } });
export const Empty = meta.story({ args: { status: 'ready', days: [] } });
export const Loading = meta.story({ args: { status: 'loading', days: [] } });
export const OneSlot = meta.story({ args: { status: 'ready', days: oneDay } });
export const Failed = meta.story({ args: { status: 'error', days: [] } });
```

This is the state matrix row for the slot list, written as code. The separation it forced, a visual component that takes data as props, is also what makes the component reusable and testable. Where a component must make its own request, Storybook can intercept network calls with a mocking addon; the documentation covers the setup.

Keep the sample data in a fixtures file and make it realistic: the long name, the day with one slot, the week with forty.

## Stories as tests

A story that renders is already a weak test, called a **smoke test**: if the component throws an error with those args, the story fails. Storybook's testing support builds three stronger checks on the same stories. Install the test runner integration with `npx storybook add @storybook/addon-vitest`, which runs every story as a test in a real browser through Vitest.

### Interaction tests

A **play function** is code attached to a story that runs after it renders. It simulates what a person does and asserts what they should then see.

```tsx
// in src/components/SlotList.stories.tsx
import { expect, fn } from 'storybook/test';

export const SelectsATime = meta.story({
  args: { status: 'ready', days: busyWeek },
  play: async ({ args, canvas, userEvent }) => {
    const slot = canvas.getByRole('radio', { name: '9:40 am' });

    await userEvent.click(slot);

    await expect(slot).toBeChecked();
    await expect(args.onSelect).toHaveBeenCalledOnce();
    await expect(canvas.getByRole('button', { name: 'Continue' })).toBeEnabled();
  },
});

export const KeyboardOnly = meta.story({
  args: { status: 'ready', days: busyWeek },
  play: async ({ canvas, userEvent }) => {
    await userEvent.tab();
    await userEvent.keyboard('{ArrowDown}');

    await expect(canvas.getByRole('radio', { name: '10:20 am' })).toBeChecked();
  },
});
```

Two details in this code are design decisions.

The queries are by **role and accessible name**: `getByRole('radio', { name: '9:40 am' })`. This finds the control the way a screen reader does. If the slot were a `div` with a click handler, the query would fail, and the failure would be a true accessibility defect. Avoid test IDs where a role will do; a test that finds elements by role is also a check that the roles and names exist ([Accessibility](../06-accessibility/README.md#semantics-name-role-value)).

The second story completes the task with the keyboard alone. It encodes the keyboard pass from the accessibility chapter so that it runs on every change.

Interaction tests run in the Storybook interface, where each step can be replayed and inspected, and from the command line:

```bash
npx vitest --project=storybook
```

### Accessibility tests

The accessibility addon runs the axe engine against every story. With `a11y: { test: 'error' }` in the preview, as configured above, a violation fails the story's test in the interface and in continuous integration. Use `'todo'` for a story with a known problem you have recorded and not yet fixed, so that the rest stay enforced.

Because the check runs per story, it covers states that a scan of the running application never reaches: the error message's contrast, the disabled button, the dark theme. The limit from [Accessibility](../06-accessibility/README.md#verifying) still applies. The scan finds what a program can detect, and the keyboard and screen reader passes remain necessary.

### Visual tests

A **visual test** takes a screenshot of every story and compares it with an approved baseline. A difference is shown to a person, who accepts it as intended or rejects it as a regression. Storybook's maintainers run a service for this, Chromatic; other tools do the same job. Visual tests catch what no other test sees: a token change that shifts the padding of forty components by 2 pixels. [Testing Designs](../10-testing-designs/README.md) treats them in full.

### Reasoning check

A team has stories for the button's five visual states and no play functions. A refactor changes the button so that it calls `onClick` even while `loading` is true. Predict which checks catch it.

None of the existing ones. The stories still render, so the smoke test passes. The pixels are unchanged, so a visual test passes. The accessibility scan passes. The defect is behavioral: a double tap now books twice. It needs an interaction test on the `Loading` story that clicks the button and expects the mock handler not to have been called. The lesson is general: each kind of test sees one kind of change, and a state that has behavior needs a play function.

## Documentation from stories

Storybook can generate a documentation page for each component from its stories and its TypeScript types. Adding `tags: ['autodocs']` to a component's meta produces a page with a description, a live example, a table of props taken from the type definitions and their comments, and every story rendered in turn.

This satisfies three of the five documentation needs from [Design Systems](../08-design-systems/README.md#documentation) with no extra writing: every variant and state live, and the props generated from code. The remaining two, what the component is for and when not to use it, need a person. Write them as a short paragraph and a "do and do not" pair in the documentation page. The comments on each prop in the type definition appear in the table, so write those for the reader of the documentation, not for yourself.

Publish the built Storybook as a static site so that designers, product managers, and engineers can open it without running code. It then serves as the reference in design reviews: a discussion about the empty state happens in front of the real empty state.

## Where this leads

[Testing Designs](../10-testing-designs/README.md) places story-based tests in a full strategy alongside usability tests and experiments. [Consistency at Scale](../11-consistency-at-scale/README.md) uses the published Storybook as the place where a team, and the AI agents that write code for it, look up which component to use. For how component tests relate to unit and contract tests, see [Testing](../../software-engineering/03-testing/README.md) in *Software Engineering*.

### Further reading

- Storybook, [documentation](https://storybook.js.org/docs): writing stories, interaction testing, and accessibility testing (free).
- Storybook, [tutorials](https://storybook.js.org/tutorials/) (free).
- Testing Library, [About queries](https://testing-library.com/docs/queries/about/) (free; explains why to query by role).

## Exercise

**Scenario.** Put Fernhill's components in a workshop.

In a small React and Vite project, with your tokens from Chapter 8:

1. **Install Storybook** with the accessibility and Vitest addons, and load your tokens in the preview.
2. **Write the stories for two components**: the button, and the slot list or the appointment card. Cover every cell of the relevant rows of your state matrix, plus a long-content story and a dark-theme view.
3. **Add three interaction tests**: one that selects a time, one that completes the same task by keyboard, and one that proves a loading button ignores a press.
4. **Generate the documentation page** for one component and add a paragraph on when not to use it.

Record in the design file, as `storybook.md`, the list of stories against the state matrix and the output of the test run.

### Done when

- Every cell of the state matrix rows you covered has a story, and no story lacks a cell.
- Every interaction test finds elements by role and accessible name.
- The accessibility check runs as `'error'` and the test run passes, or each failure is recorded with its cause.
- You deliberately break the loading behavior and confirm that a test fails.

## Key terms

- **Storybook**: an open-source workshop that renders user interface components in isolation, one named state at a time, for development, documentation, and testing.
- **Story**: a named example of a component in one specific state, defined in code by the inputs that produce it.
- **Args**: the inputs passed to a component for one story; for a React component, its props.
- **Decorator**: a wrapper applied to a story that supplies surrounding markup or context, such as a theme, a width, or a data provider.
- **Fixture**: a fixed set of realistic sample data kept in a file and reused by stories and tests.
- **Play function**: code attached to a story that runs after it renders, simulating a person's actions and asserting the result.
- **Interaction test**: a test that operates a rendered component as a person would and checks what happens.
- **Smoke test**: the weakest useful test, which checks only that something runs or renders without an error.
- **Visual test**: a test that compares a screenshot of a component or page with an approved baseline and reports any difference for a person to judge.

## Summary

- States that are hard to reach in the application are the ones that ship broken. A workshop makes every state one click away.
- A story is one state, and it serves as a development environment, as documentation, and as a test case.
- Write one story per cell of the state matrix, plus the content extremes. Do not enumerate prop combinations.
- Keep data fetching out of visual components so that data states are plain args.
- Play functions test behavior, the accessibility addon tests each state, and visual tests catch appearance changes. Each sees a different kind of defect.

## Review questions

1. A component cannot be rendered in a story because it reads from a global store and the router. What does this tell you, and what is the usual fix?
   <details><summary>Answer</summary>The component is coupled to application context, so it cannot be developed, tested, or reused in isolation. Split it: a visual component that receives everything it needs as props, and a container that reads the store and the router and passes values down. The visual component then gets stories; the store and the router can be supplied by a decorator where a container must be shown.</details>
2. Why write a story with a deliberately long label?
   <details><summary>Answer</summary>The ideal mockup uses tidy content and proves nothing about real data. A long label shows whether the button wraps, truncates, or overflows its container, which is the partial state of the state matrix. With a visual test, the story also guards that behavior against later changes.</details>
3. An interaction test finds the slot with `getByTestId('slot-0940')`. What is lost compared with `getByRole('radio', { name: '9:40 am' })`?
   <details><summary>Answer</summary>The test ID query passes even if the slot is a <code>div</code> with no role and no accessible name, so it says nothing about whether a screen reader or keyboard user can find the control. The role query fails in that case. Querying by role and name makes each interaction test a check of the semantics as well.</details>
4. Which kind of story-based test would catch each change: (a) a token edit makes all card padding 2 px smaller; (b) a refactor stops the Continue button from enabling after a time is chosen; (c) the secondary text color is lightened to 3.1 to 1?
   <details><summary>Answer</summary>(a) A visual test, because only the pixels changed. (b) An interaction test with a play function that selects a time and expects Continue to be enabled. (c) The accessibility test, which reports a contrast violation; a visual test would also show the change, but a reviewer might accept it without noticing that it fails the threshold.</details>
5. A component has four props with 3, 2, 2, and 4 possible values. Should it have 48 stories?
   <details><summary>Answer</summary>No. Stories should cover the states a person can see and the inputs that could break the layout: each variant, each interactive state, the content extremes, and the data states. Most of the 48 combinations show nothing new and would cost review time on every visual change. Use the state matrix as the measure of coverage.</details>
