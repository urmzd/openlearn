# Accessibility

An interface is accessible when people can use it whatever their vision, hearing, movement, or cognition. That group is larger than it first appears. It includes a person who is blind and uses a screen reader, and it also includes a person with a broken wrist, a person reading a phone in direct sun, a person of 70 whose near vision has faded, and a person in enough pain that concentrating is hard. Fernhill's patients are in the last three groups by the nature of the clinic.

Accessibility is often scheduled as a review at the end of a project, where it becomes a list of expensive repairs. This chapter treats it as a property you build in: choose the right element, give it a name, make it work from a keyboard, and most requirements are met before anyone audits anything. It then shows how to verify the result, and what the automated tools cannot see.

> **Learning objectives**
> - State the four WCAG principles and the conformance levels, and find the criterion behind a requirement.
> - Build controls from native HTML elements so that they have a role, a name, a state, and keyboard behavior.
> - Check a screen for keyboard operation, focus visibility, contrast, target size, reflow, and motion.
> - Run a manual audit with a keyboard and a screen reader, and say what an automated scan does and does not prove.

## Before you begin

You should have worked through [Layout, Type, and Color](../04-layout-type-and-color/README.md), for contrast, and [States, Flows, and Words](../05-states-flows-and-words/README.md), for focus, labels, and errors. This chapter assumes you can read HTML. The primary reference is the [Web Content Accessibility Guidelines (WCAG) 2.2](https://www.w3.org/TR/WCAG22/) (free), read through its [quick reference](https://www.w3.org/WAI/WCAG22/quickref/). A supplement is the [ARIA Authoring Practices Guide](https://www.w3.org/WAI/ARIA/apg/) (free), which specifies the keyboard behavior of common components.

## The standard

WCAG is published by the World Wide Web Consortium. Version 2.2 organizes its requirements, called **success criteria**, under four principles, often abbreviated POUR:

| Principle | Meaning | Example criterion |
|---|---|---|
| **Perceivable** | People can perceive the content through a sense they have | 1.4.3 Contrast (Minimum) |
| **Operable** | People can operate every control with the input they use | 2.1.1 Keyboard |
| **Understandable** | People can understand the content and predict the behavior | 3.3.1 Error Identification |
| **Robust** | The content works with browsers and assistive technology | 4.1.2 Name, Role, Value |

Each criterion has a level: A, AA, or AAA. **Level AA** is the usual target; it is the level that most laws and procurement rules refer to. AAA criteria are valuable in specific contexts and are not expected of a whole product.

Read the standard as a set of testable statements, each with a number. When someone says "the contrast is too low", the useful reply names the criterion (1.4.3), the threshold (4.5 to 1), and the measured value. That turns a matter of opinion into a defect with a pass condition.

Conformance is a claim about every page and every criterion. Do not make it on the strength of a few checks. Say what you tested, what passed, and what you have not verified.

## Semantics: name, role, value

A screen reader does not look at the screen. It reads a structure that the browser builds from the HTML, called the **accessibility tree**, in which each element has three things:

- a **role**: what kind of thing it is (button, link, heading, checkbox);
- an **accessible name**: what it is called ("Book this time");
- a **state or value**, where relevant (checked, expanded, disabled, "3 of 5").

Criterion 4.1.2 requires all three for every control. Native HTML elements supply them without extra work. Compare two ways to make the same control:

```html
<!-- Looks like a button. Is not one. -->
<div class="btn" onclick="book()">Book this time</div>

<!-- Is a button. -->
<button type="button" onclick="book()">Book this time</button>
```

The `div` has no role, so a screen reader announces only the text. It cannot receive keyboard focus, so a keyboard user cannot reach it. It does not respond to Enter or Space. Fixing it by hand requires a role attribute, a tab index, and two key handlers, and the result is a worse copy of the `button` element. The first rule of accessible construction is therefore to **use the native element**: `button` for actions, `a` for navigation, `input` with a `label` for data, `h1` to `h6` for headings, `ul` for lists, `table` for tabular data.

### Names

Every control and every meaningful image needs an accessible name, and the name comes from a different place for each:

```html
<!-- A field takes its name from its label. -->
<label for="mobile">Mobile number</label>
<input id="mobile" type="tel" autocomplete="tel">

<!-- An icon-only button needs a name the eye cannot see. -->
<button type="button" aria-label="Close">
  <svg aria-hidden="true">...</svg>
</button>

<!-- An informative image is named by its alt text. A decorative one is silenced. -->
<img src="map.png" alt="Map: Fernhill Clinic is on Hale Street, opposite the library">
<img src="divider.png" alt="">
```

A placeholder is not a name, for the reasons in [States, Flows, and Words](../05-states-flows-and-words/README.md#forms). An icon with no name is announced as "button", which tells the listener nothing.

### Structure

Headings and landmarks are how a screen reader user skims. They jump from heading to heading the way a sighted person scans for bold text. Use one `h1` for the page title, `h2` for its sections, and do not skip levels to get a smaller font; set the size with CSS. Wrap the main regions in `header`, `nav`, `main`, and `footer` so that a person can jump straight to the content.

### ARIA, and when not to use it

**ARIA** (Accessible Rich Internet Applications) is a set of HTML attributes that set a role, a name, or a state directly: `role="dialog"`, `aria-expanded="true"`, `aria-label="Close"`. It exists for components that HTML has no element for, such as tabs, comboboxes, and tree views.

ARIA changes only what is announced. It adds no behavior. `role="button"` on a `div` makes a screen reader say "button" and does nothing to make the `div` focusable or pressable. An element that claims to be a button and does not act like one is worse than one that claims nothing. Hence the working rule, stated in the Authoring Practices Guide: no ARIA is better than bad ARIA. Reach for a native element first, a well-tested component library second, and hand-written ARIA last, following the pattern in the Authoring Practices Guide exactly.

## Operable: keyboard, focus, and targets

### Keyboard

Criterion 2.1.1 requires that everything can be done with a keyboard alone. This serves people who cannot use a mouse, people using switch devices and voice control that drive the same mechanism, and anyone who prefers keys. The expected behavior is conventional:

| Key | Does |
|---|---|
| Tab / Shift+Tab | Moves focus to the next or previous interactive element |
| Enter | Activates a link or a button |
| Space | Activates a button; toggles a checkbox |
| Arrow keys | Move within one component: radio group, tabs, menu, listbox |
| Escape | Closes a dialog, a menu, or a popover |

Focus order should follow reading order, which it does automatically when the HTML order matches the visual order. A person must never be trapped: criterion 2.1.2 requires that focus can always leave a component by keyboard.

### Focus

The **focus indicator** is the outline around the element that will receive the next key press. Criterion 2.4.7 requires it to be visible. Removing it, usually with `outline: none` because someone disliked the look, makes the product unusable by keyboard: the person is pressing Tab with no idea where they are. Style it; never remove it. A 2-pixel outline in a color with at least 3 to 1 contrast against its surroundings, offset slightly from the element, is a sound default. Criterion 2.4.11, new in version 2.2, adds that the focused element must not be entirely hidden behind a sticky header or a banner.

Dialogs need **focus management**, which the page does not do for you unless you use the native `dialog` element or a library that handles it. When a dialog opens, focus moves into it. While it is open, Tab cycles inside it. Escape closes it. When it closes, focus returns to the control that opened it. If any of the four is missing, a keyboard user ends up typing into the page behind the dialog.

### Target size

Criterion 2.5.8, also new in version 2.2, sets a minimum **target size** of 24 by 24 CSS pixels at level AA, or enough spacing that a 24-pixel circle centered on each target does not overlap its neighbor. The AAA criterion 2.5.5 asks for 44 by 44, which matches the long-standing platform guidance for touch. Fitts's law in [How People See and Decide](../02-how-people-see-and-decide/README.md#fittss-law) gives the reason. For Fernhill's patients, treat 44 pixels as the working minimum for anything tapped on a phone, and 24 as the floor for dense desktop controls.

![A 44 by 44 target meets AAA, a 24 by 24 target meets the AA floor, smaller targets pass AA when 24-pixel circles around them do not overlap, and fail when the circles overlap.](figures/target-size.svg)

## Perceivable: contrast, color, size, and motion

Four checks cover most of this principle.

**Contrast.** Text needs 4.5 to 1 against its background, or 3 to 1 when it is large: at least 24 pixels, or at least 18.66 pixels and bold (criterion 1.4.3). The visible boundary of a control, such as a field's outline, and meaningful parts of graphics need 3 to 1 (criterion 1.4.11). The calculation is in [Layout, Type, and Color](../04-layout-type-and-color/README.md#contrast-computed).

**Color is never the only signal** (criterion 1.4.1). An error marked only by a red border is invisible to some people. Add text and an icon. A link inside a paragraph needs an underline or another non-color cue.

**Text can grow, and the page reflows.** People enlarge text. Criterion 1.4.4 requires that text can be resized to 200% without losing content, and criterion 1.4.10 requires that content reflows into one column at a width of 320 CSS pixels with no horizontal scrolling. Both fail when sizes are fixed in pixels inside fixed-height boxes. Use relative units for type, let containers grow with their content, and test at 200% zoom.

**Motion can be reduced.** Honor the operating system's setting:

```css
@media (prefers-reduced-motion: reduce) {
  * {
    animation-duration: 0.01ms !important;
    transition-duration: 0.01ms !important;
    scroll-behavior: auto !important;
  }
}
```

## Understandable: forms and errors

The form rules in [States, Flows, and Words](../05-states-flows-and-words/README.md#forms) are mostly WCAG criteria under other names. Criterion 3.3.2 requires labels or instructions. Criterion 3.3.1 requires that an error is identified in text. To make the error reach a screen reader user, connect it to the field and mark the field as invalid:

```html
<label for="mobile">Mobile number</label>
<input id="mobile" type="tel" autocomplete="tel"
       aria-invalid="true" aria-describedby="mobile-error">
<p id="mobile-error">Enter a mobile number with 10 digits, for example 0412 555 019.</p>
```

When focus lands on the field, the screen reader announces the label, the invalid state, and the message. Without `aria-describedby`, a sighted person sees the message and a blind person hears only "Mobile number, edit text".

Version 2.2 added two criteria that reduce effort for everyone. Criterion 3.3.7 says not to ask for the same information twice in one process. Criterion 3.3.8 says that signing in must not depend on a memory or puzzle test with no alternative, which means allowing password managers and pasted codes.

### Reasoning check

Fernhill's slot list is built as a grid of `div` elements with click handlers. The times are white text on the accent color. A selected time is shown only by a darker fill. Predict at least three failures before reading on.

First, the `div` elements have no role and cannot take focus, so a keyboard or screen reader user cannot choose a time at all (2.1.1 and 4.1.2). Second, the selected state is conveyed by color alone (1.4.1) and is not exposed to assistive technology. Third, a darker fill may differ too little from the unselected fill to be seen. The repair is structural: make the times a group of radio inputs or buttons with a pressed state, so that role, focus, arrow-key movement, and the selected state all come from the element, and add a check mark or a border to the selected time so that it does not depend on color.

## Verifying

Run three passes. They are listed by cost, and each finds what the one before cannot.

**1. An automated scan.** Tools built on the axe engine, such as browser extensions and the Storybook accessibility addon in [Storybook](../09-storybook/README.md), check the rendered page for defects a program can detect: missing names, contrast below the threshold, invalid ARIA, duplicate IDs. A scan takes seconds and belongs in continuous integration.

Know its limit. Deque, the company that maintains axe, [reports](https://www.deque.com/blog/automated-testing-study-identifies-57-percent-of-digital-accessibility-issues/) that automated tests found about 57% of the issues in its own audit data, counted by volume. The remaining share needs a person. A scan can confirm that an image has alt text. It cannot tell whether the text describes the image. It cannot tell whether the focus order makes sense or whether an error message helps. A clean scan means no detectable defects were found, and it is not evidence of conformance.

**2. A keyboard pass.** Put the mouse away and complete the task.

- Can you reach every control with Tab, in an order that follows the layout?
- Can you always see where focus is?
- Does every control work with Enter or Space, and every dialog close with Escape?
- When a dialog closes, does focus return to where it was?
- Is anything reachable only by hovering?

This takes five minutes a flow and finds most serious barriers.

**3. A screen reader pass.** Use the one built into your system: VoiceOver on macOS and iOS, TalkBack on Android, Narrator on Windows, or the free NVDA on Windows. Complete the task with the display ignored. Listen for controls announced without a name, states that are not announced, errors that appear silently, and headings that do not describe the page.

Then, where you can, watch people who use assistive technology every day. They work differently from a designer who turned a screen reader on for ten minutes, and they find different problems.

## Where this leads

Accessibility checks become automatic for every component state in [Storybook](../09-storybook/README.md) and part of the test strategy in [Testing Designs](../10-testing-designs/README.md). The design system in [Design Systems](../08-design-systems/README.md) is where accessibility pays off most: a correct button is correct in every place it is used.

### Further reading

- W3C, [How to Meet WCAG (Quick Reference)](https://www.w3.org/WAI/WCAG22/quickref/) (free).
- W3C, [ARIA Authoring Practices Guide](https://www.w3.org/WAI/ARIA/apg/) (free).
- Heydon Pickering, [Inclusive Components](https://inclusive-components.design/) (free online).
- The A11Y Project, [Checklist](https://www.a11yproject.com/checklist/) (free).

## Exercise

**Scenario.** Review your Fernhill designs, and one real site, against this chapter.

Add `accessibility-review.md` to the design file, in two parts:

1. **A real audit.** Pick the booking or checkout flow of any live website. Run all three passes: an automated scan with a browser extension, a keyboard pass, and a screen reader pass. Record each finding with the criterion number, what you observed, and the repair.
2. **A design review.** For your Fernhill screens, write the element you will use for each control, its accessible name, its states, and its keyboard behavior. Record target sizes and the contrast of every text and control boundary in both themes.

### Done when

- The real audit has at least one finding that the automated scan missed.
- Every finding names a criterion and a pass condition.
- Every Fernhill control maps to a native element or a named pattern from the Authoring Practices Guide.
- The review ends with a list of what you did not test.

## Key terms

- **Web Content Accessibility Guidelines (WCAG)**: the World Wide Web Consortium's standard of testable accessibility requirements, organized under four principles and three conformance levels.
- **Success criterion**: one numbered, testable WCAG requirement, such as 1.4.3 Contrast (Minimum), with a level of A, AA, or AAA.
- **Assistive technology**: software or hardware that people use to operate a computer in another way, such as a screen reader, a screen magnifier, a switch device, or voice control.
- **Screen reader**: assistive technology that speaks or outputs in braille the content and controls of an interface, driven by the keyboard or by touch gestures.
- **Accessibility tree**: the structure a browser builds from a page for assistive technology, in which every element has a role, a name, and a state.
- **Accessible name**: the text by which assistive technology identifies a control or image, taken from a label, the element's content, alt text, or an ARIA attribute.
- **ARIA**: a set of HTML attributes that set a role, name, or state for assistive technology without adding any behavior.
- **Focus indicator**: the visible outline on the element that will receive the next keyboard input.
- **Focus management**: moving keyboard focus deliberately when the interface changes, for example into a dialog when it opens and back to the opening control when it closes.
- **Target size**: the area that responds to a tap or a click; WCAG 2.2 sets a minimum of 24 by 24 CSS pixels at level AA.

## Summary

- Accessibility serves permanent, temporary, and situational limits, which together include most people at some time.
- WCAG gives each requirement a number and a pass condition. Level AA is the usual target.
- Use native elements. They supply role, name, state, and keyboard behavior. ARIA only changes what is announced.
- Check keyboard operation, visible focus, focus management in dialogs, contrast, target size, reflow at 200%, and reduced motion.
- Verify in three passes: automated scan, keyboard, screen reader. A clean scan is not conformance.

## Review questions

1. A developer builds a toggle from a styled `div` with a click handler and adds `role="switch"`. What still does not work?
   <details><summary>Answer</summary>ARIA changes what is announced and adds no behavior. The <code>div</code> still cannot receive keyboard focus and does not respond to Space or Enter. It also needs its state exposed with <code>aria-checked</code>, kept in step with the visual state. A native checkbox input, styled as a switch, supplies all of it.</details>
2. Which WCAG criteria does a design fail if an error is shown only by turning the field's border red?
   <details><summary>Answer</summary>1.4.1 Use of Color, because color is the only signal, and 3.3.1 Error Identification, because the error is not described in text. A screen reader user gets no announcement at all unless the message is connected to the field with <code>aria-describedby</code> and the field is marked <code>aria-invalid</code>.</details>
3. An automated scan of a page reports zero issues. What can you conclude?
   <details><summary>Answer</summary>That none of the defects the tool can detect are present. You cannot conclude that the page conforms to WCAG or that it is usable. The scan does not judge whether alt text is accurate, whether focus order is logical, whether the keyboard can complete the task, or whether error messages help. Those need a keyboard pass, a screen reader pass, and testing with people.</details>
4. A dialog opens, and pressing Tab moves focus to links on the page behind it. Name the missing behavior and the full set of rules for a dialog.
   <details><summary>Answer</summary>Focus management is missing. On open, focus moves into the dialog. While open, Tab and Shift+Tab cycle within it. Escape closes it. On close, focus returns to the control that opened it. The native <code>dialog</code> element opened with <code>showModal()</code> provides most of this.</details>
5. Buttons in a toolbar are 20 by 20 px icons placed 2 px apart. Do they meet criterion 2.5.8? What is the smallest change that makes them pass?
   <details><summary>Answer</summary>No. They are smaller than 24 by 24 CSS pixels and too close for the spacing exception: a 24 px circle centered on each icon overlaps its neighbor, because the centers are 22 px apart. Increase the clickable area of each button to 24 by 24 px with padding, keeping the icon at 20 px, or space the centers at least 24 px apart.</details>
