# Consistency at Scale

A design system that exists is not the same as a design system that is used. The usual history goes like this. A team builds good tokens and components. Six months later the product contains the system's button, two older buttons, a button someone restyled for a campaign, and a dozen hard-coded colors that are nearly the token values. Nobody decided to be inconsistent. Each deviation was the fastest path for one person on one afternoon.

Consistency at scale is therefore an engineering and organizational problem more than a visual one. The question is how to make the consistent path the easiest one for every contributor, including the AI agents that now write a large share of interface code, and how to notice when the product drifts anyway. This chapter covers the mechanisms, from the most automatic to the most human: constraints in the materials, lint rules, written standards and agent skills, review, governance, and measurement.

> **Learning objectives**
> - Explain why interfaces drift and rank the mechanisms that prevent it by how reliably they work.
> - Enforce token and component use with lint rules, and migrate old code with a deprecation path.
> - Write a design standard that people and AI agents can follow, including a list of known mishaps and a verification step.
> - Choose a contribution and release model for a design system, and measure its adoption.

## Before you begin

You should have worked through [Design Systems](../08-design-systems/README.md), [Storybook](../09-storybook/README.md), and [Testing Designs](../10-testing-designs/README.md). The primary reference is Nathan Curtis's [Team Models for Scaling a Design System](https://nathanacurtis.substack.com/p/team-models-for-scaling-a-design-system-2cf9d03be6a0) (free). For lint tooling and review as general practice, see [Code Review and CI](../../software-engineering/06-code-review-and-ci/README.md) in *Software Engineering*.

## Why interfaces drift

Drift has four ordinary causes, and each points to a different remedy.

| Cause | Example | Remedy |
|---|---|---|
| **The system lacks what is needed** | No compact button exists, so someone shrinks one with custom CSS | A contribution path that is faster than a workaround |
| **The right part is hard to find** | A second date picker is built because nobody knew about the first | Documentation, search, a published Storybook |
| **The wrong thing is easier** | Typing `#0f766e` is quicker than looking up the token name | Lint rules; editor autocompletion for tokens |
| **Nobody is looking** | A token change breaks forty screens that no one opened | Visual regression tests; audits |

Notice what is absent from the list: people not caring. Treating drift as a discipline problem leads to guidelines that ask everyone to try harder, which works for about a month. Treating it as a design problem, where the users are your colleagues, leads to changing what is easy.

## The ladder of enforcement

Mechanisms for consistency differ in how much they depend on someone remembering. Order them from the most reliable to the least.

| Rung | Mechanism | Depends on |
|---|---|---|
| 1 | **The wrong thing cannot be expressed.** The button has no `color` prop. | Nothing; it holds on every use |
| 2 | **The wrong thing fails automatically.** A lint rule rejects a raw hex value; a visual test flags a changed pixel. | The check being configured and enforced in continuous integration |
| 3 | **The right thing is the default.** Project templates, snippets, and generators start from system components. | People starting from the template |
| 4 | **The right thing is written down.** A standard, guidelines, do and do not examples. | People, or agents, reading it |
| 5 | **Someone catches it.** Design review, code review, audits. | A reviewer's attention and knowledge |

![The five rungs from most to least reliable: cannot be expressed, fails automatically, right by default, written down, someone catches it.](diagrams/enforcement-ladder.svg)

Push every rule as high up the ladder as it will go. A rule that can be a constraint in a component API should not be a lint rule. A rule that can be a lint rule should not be a line in a document. Reserve the lower rungs for what cannot be automated: judgment about whether this is the right component for this task, or whether the screen needs this element at all.

Chapters 8 to 10 built rungs 1 and 2 for components. The rest of this chapter covers what remains.

## Lint rules

A linter reads source code and reports patterns you have forbidden. For interfaces, three kinds of rule do most of the work.

**No raw values.** Colors, and ideally spacing and type sizes, must come from tokens. Stylelint's built-in `color-no-hex` rule rejects hex colors in stylesheets:

```json
{
  "rules": {
    "color-no-hex": true
  },
  "overrides": [
    { "files": ["src/tokens.css"], "rules": { "color-no-hex": null } }
  ]
}
```

The override permits hex values in exactly one file, the generated token output. Everywhere else a color must be written as `var(--color-accent)`.

**No bypassing the system.** ESLint's `no-restricted-imports` rule can forbid importing a raw library component where a system component wraps it, and forbid deprecated components by name, with a message that says what to use instead:

```js
// eslint.config.js (excerpt)
'no-restricted-imports': ['error', {
  paths: [
    { name: '@/legacy/OldButton', message: 'Use Button from @/components.' },
  ],
}],
```

**Accessibility patterns.** The `eslint-plugin-jsx-a11y` plugin reports images without alt text, click handlers on non-interactive elements, and labels not associated with a control, as you type.

Two properties make a lint rule effective. Its message must say what to do, not only what is wrong, because the message is read at the moment of the mistake and is the cheapest documentation you will ever write. And it must run as an error in continuous integration, so that it cannot be ignored. A rule that only warns accumulates hundreds of warnings that nobody reads.

### Introducing a rule to an old codebase

Turning on `color-no-hex` in a product with 900 raw hex values produces 900 errors and a revolt. Use a ratchet:

1. **Count** the current violations and record the number.
2. **Stop the growth.** Fail the build only if the count rises. New code must comply; old code is tolerated.
3. **Burn down.** Fix violations in batches, by hand or with a **codemod**, a script that rewrites source code mechanically, for example replacing each known hex value with its token.
4. **Enforce.** When the count reaches zero, turn the rule on as a plain error.

### Deprecation

Removing or changing a component follows the same shape. Mark the old one as deprecated with a message naming the replacement, publish a migration guide or a codemod, measure the remaining uses, and remove it in a major release when the count is zero or the notice period ends. [Deprecation policy](../../software-engineering/07-releases-and-deprecation/02-deprecation-policy.md) in *Software Engineering* covers the general practice.

## Written standards, for people and agents

Some rules cannot be linted. "One primary action per screen." "Do not add a label that restates the value." "Use the customer's word for the thing." These are judgments, and they live on rung 4: written down, with examples.

This rung has become much more important. A growing share of interface code is written by AI coding agents, and an agent follows the instructions and examples it is given. With no standard, it produces the average of everything it has seen: a hero section, three cards, a gradient, and a button in every corner. With a precise standard, it produces your product. The standard you write for a new colleague and the one you write for an agent are now the same document.

### What a usable standard contains

A standard that changes behavior is short and operational. Four parts are enough.

**1. An order of work.** A numbered procedure, not a philosophy:

```markdown
1. Find the project's existing design first: tokens, components, sibling screens. Match them.
2. Name the job of the screen and the person's next action.
3. List every text and control you plan to add, each with what the person does or learns from it.
   Drop the ones with no answer.
4. Build with existing components and tokens. Add nothing new without a stated reason.
5. Run it and look at it: phone width and desktop width, light and dark.
6. Check the result against the mishap list. Report what you did not verify.
```

Step 3 is the single most effective instruction in the list. Asking of every element "what does the person do or learn with this?" removes the unearned labels, badges, helper lines, and buttons that make generated interfaces feel cluttered.

**2. A mishap list.** A **mishap list** is a record of real mistakes that were made and corrected on this product, most frequent first. It is more useful than general principles because it is specific to how this team and its tools actually fail.

```markdown
- Unearned text and controls: labels, tags, and buttons nobody asked for. Remove; do not replace.
- Inconsistent controls: chevrons, icon sizes, or button heights that differ between similar controls.
- Missing structure: comparable records that are not in a table; elements that share no alignment line.
- Fonts that silently fall back: check the computed font family in the browser, not the stylesheet.
- Text below 4.5 to 1 on its actual background, especially secondary gray.
```

Every time a review catches something, ask whether it belongs on the list. A list that grows from real corrections becomes the most valuable page in the system.

**3. Examples and counterexamples.** A correct screen and an incorrect one side by side, with the reason. People and models both learn faster from a pair than from a paragraph.

**4. A verification step that requires looking.** State that work on anything visible is finished only when its author has run it, captured it at the required sizes and themes, and compared the capture against the mishap list. Passing tests and a correct stylesheet are not visual proof: a font can fail to load, an element can overflow its container, and no type checker will say so.

### Packaging the standard as an agent skill

An **agent skill** is a folder of instructions that an AI agent loads when a task matches it. The common layout, described by the open [Agent Skills](https://agentskills.io/) specification, is a `SKILL.md` file with a name and a description at the top, followed by the instructions, with longer reference files beside it that the agent reads only when needed.

```text
design-standard/
├── SKILL.md              name, description, order of work, mishap list
└── references/
    ├── web-design.md     the full standard for pages and product UI
    ├── components.md     which component to use for which job
    └── precedents.md     products studied, with what to take and what to leave
```

```markdown
---
name: design-standard
description: Design, change, or review any screen in this product. Use when building
  a page or component, reviewing a UI or a screenshot, or fixing spacing, alignment,
  clutter, or inconsistent controls.
---

# Design standard

## Order of work
1. Find the project's existing design first...
```

The description matters most, because it is what the agent reads when deciding whether to load the skill. Write it as the list of situations in which the skill applies. Keep the main file short, since it is loaded in full, and move detail into the reference files.

Three practices keep a skill honest. Store it in version control with the product, so that a change to the standard is reviewed like a change to code. Record precedents as principles with measurements ("two typefaces, three sizes; one accent with a single meaning"), and state for each what to take and what to leave, so that an agent shown a reference site translates it into your tokens instead of copying it. And test the skill the way you test a component: give an agent a task with it, look at the result, and add to the mishap list whatever went wrong.

### Reasoning check

A team's agent keeps producing screens with a filled primary button in the header, another in the hero, and a third in a sticky bar. The team adds a line to the standard: "Avoid too many buttons." Predict whether this works, and write a better rule.

It will not work reliably. "Too many" has no threshold, so neither a person nor an agent can check their work against it. A better rule is specific and checkable: "One filled button per screen, for the primary action. Other actions use the secondary variant or a link. On phones, if a sticky action bar is present, the page has no other filled button." Better again, move part of it up the ladder: a lint rule or a test that counts primary buttons rendered on each page story. The general lesson is to write rules that can be checked against a screenshot.

## Review and audits

Human review is rung 5, the least reliable and still necessary, because it is the only place judgment gets applied.

**Design review of built work** happens in the browser, on the running product or its stories, not on a mockup. Capture the screen before and after the change, at the same size and state, and compare. Review the states, not only the ideal one.

**An interface inventory** is the audit that reveals drift across a whole product. Take a screenshot of every instance of each kind of element, every button, every heading, every form field, every color, and group them on one page. The result is usually a shock: nineteen button styles, eleven grays. It is the most persuasive artifact for funding a design system, and repeating it yearly shows whether drift is falling.

## Governance

A design system needs answers to three questions about people.

### Who maintains it

Nathan Curtis describes three team models.

| Model | How it works | Risk |
|---|---|---|
| **Solitary** | One product team builds the system for itself and others borrow it | It serves that team's needs and stalls when they are busy |
| **Centralized** | A dedicated team builds and maintains it for everyone | It can drift from what product teams really need and become a bottleneck |
| **Federated** | Designers and engineers from several product teams maintain it together | Slow decisions without a clear owner |

Most mature organizations settle on a small central team that owns quality and releases, with contributions from product teams. The central team's job is to be faster to work with than to work around.

### How it changes

Publish a **contribution model**: a short statement of how to propose a change and how the decision is made. A workable one has three paths.

- **A fix** to an existing component: open a pull request, and the system team reviews it within a stated time.
- **A new variant or component**: a short proposal covering the need, the screens that will use it, and the alternatives tried. This is the rule of three from [Design Systems](../08-design-systems/README.md#when-to-make-a-component) as a process.
- **A local exception**: allowed, labelled in code with a reason, and counted. Exceptions are information. Five teams making the same exception is a missing component.

The response time is the number to protect. If a proposal waits three weeks, people stop proposing and start working around.

### How it is released

Treat the system as a versioned package under semantic versioning, as in [Commits, SemVer, and releases](../../software-engineering/07-releases-and-deprecation/01-commits-semver-and-releases.md) in *Software Engineering*.

| Change | Version | Example |
|---|---|---|
| **Major** | Breaks existing uses | A prop is removed; a token is renamed |
| **Minor** | Adds, without breaking | A new variant; a new component |
| **Patch** | Fixes | A focus ring that was clipped |

A purely visual change needs a judgment call. Darkening the secondary text color breaks no code and alters every screen. Many teams treat a visible change to an existing component as at least a minor release with a changelog entry and screenshots, so that consumers can review the visual difference before upgrading.

## Measuring adoption

You cannot manage what you cannot see, and a design system's health can be counted from the codebase.

| Measure | How to get it | What it tells you |
|---|---|---|
| **Component adoption** | Count rendered system components against all interactive elements, by static analysis | How much of the product the system covers |
| **Raw value count** | Count hex colors and pixel values outside token files | Drift in styling; should fall toward zero |
| **Deprecated uses** | Count imports of deprecated components | Migration progress |
| **Exceptions** | Count labelled local overrides, by team and by reason | Where the system fails its users |
| **Time to answer** | Median time from proposal to decision | Whether contributing beats working around |

Track the trend, not the level. Adoption that rises and exceptions that fall mean the system is winning. Be careful with adoption as a target on its own: it can be raised by forcing components into places they do not fit, which is the misuse described in Chapter 8. Pair it with the outcome measures from [Testing Designs](../10-testing-designs/README.md), because the purpose of consistency is that people can use the product, not that a chart goes up.

## Where this leads

This chapter completes the systems half of the book. The standard, the lint rules, and the adoption measures are staff-level work, as defined in [The Work and the Bar](../01-the-work-and-the-bar/README.md#what-changes-with-level): they improve screens you never draw. [Portfolio and Interviews](../12-portfolio-and-interviews/README.md) shows how to present such work, which is harder to show than a screen and worth more.

### Further reading

- Nathan Curtis, [Team Models for Scaling a Design System](https://nathanacurtis.substack.com/p/team-models-for-scaling-a-design-system-2cf9d03be6a0) (free).
- Brad Frost, [Interface Inventory](https://bradfrost.com/blog/post/interface-inventory/) (free).
- Stylelint, [color-no-hex](https://stylelint.io/user-guide/rules/color-no-hex/) (free).
- [Agent Skills](https://agentskills.io/) specification (free).

## Exercise

**Scenario.** Fernhill is growing into a group of four clinics with a second product team and an AI coding agent that both teams use. Make the design hold.

Add to the design file:

1. **`inventory.md`**: an interface inventory of a real product you use, or of your own Fernhill screens: every distinct button, text style, and color, counted and grouped.
2. **`lint.md`**: three lint rules for your Fernhill project, each with its configuration, the message it shows, and the mistake it prevents. Turn one on and show it failing on a deliberate violation.
3. **`design-standard/`**: a skill folder with a `SKILL.md` containing an order of work and a mishap list of at least six entries drawn from your own mistakes in earlier chapters, and one reference file.
4. **`governance.md`**: a one-page contribution model with the three paths, a response-time commitment, a versioning rule for visual changes, and the three measures you would track.

### Done when

- Every rule in the standard can be checked against a screenshot or the code; none uses "too many", "clean", or "consistent" without a threshold.
- Every entry in the mishap list comes from a mistake you actually made, with the correction.
- Each lint message says what to use instead.
- If you have access to an AI coding agent, you gave it one screen to build with the skill and one without, and recorded the differences.

## Key terms

- **Design drift**: the gradual divergence of a product's interface from its design system as individual, locally reasonable deviations accumulate.
- **Lint rule**: an automated check that reads source code and reports a forbidden pattern, such as a raw color value or a deprecated import.
- **Codemod**: a script that rewrites source code mechanically across a codebase, used to migrate many files to a new token, component, or API.
- **Mishap list**: a maintained record of mistakes that were actually made and corrected on a product, used as a checklist for new work.
- **Agent skill**: a folder of instructions and reference files that an AI agent loads when a task matches its description, used to give the agent a team's standard.
- **Interface inventory**: an audit that collects every instance of each kind of interface element in a product on one page, to reveal inconsistency.
- **Contribution model**: a published statement of how changes to a design system are proposed, decided, and released.
- **Adoption metric**: a count taken from the codebase of how much of a product is built from the design system, such as the share of system components or the number of raw values.

## Summary

- Drift comes from missing parts, parts that are hard to find, wrong paths that are easier, and nobody looking. It is a design problem whose users are your colleagues.
- Push each rule as high up the enforcement ladder as it will go: impossible, then automatically failing, then default, then written, then reviewed.
- Lint rules need actionable messages and must fail the build. Introduce them to old code with a ratchet.
- Write the standard as an order of work, a mishap list, examples, and a verification step that requires looking. Package it as a skill for AI agents.
- Govern the system with a fast contribution path, semantic versions, and adoption measures tracked as trends.

## Review questions

1. A rule says that destructive actions must use the danger variant. Place three ways of enforcing it on the ladder, from most to least reliable.
   <details><summary>Answer</summary>Most reliable: make it a constraint in the materials, for example a <code>ConfirmDelete</code> component that always renders the danger button, so the wrong variant cannot be chosen. Next: an automated check, such as a test that finds buttons named "Delete" and asserts their variant. Least: a line in the written standard and attention in review. Use the highest rung that the rule allows.</details>
2. A team enables a no-raw-colors lint rule as a warning. Six months later there are 1,400 warnings. What went wrong, and how should the rule have been introduced?
   <details><summary>Answer</summary>Warnings do not block anything, so they accumulate until nobody reads them. Use a ratchet: record the current count, fail the build only when the count rises so that new code complies, burn the old violations down with batches or a codemod, and switch the rule to an error when the count reaches zero.</details>
3. Why is a mishap list more useful to an AI agent than a list of design principles?
   <details><summary>Answer</summary>Principles such as "be clear and consistent" are true and uncheckable. A mishap list names specific failures that this product's contributors have actually produced, in a form that can be checked against a screenshot: unearned labels, fonts that fell back, gray text below 4.5 to 1. It targets the real error distribution, and it grows each time a review catches something new.</details>
4. The standard says to verify by "running it and looking." Why are passing tests and a correct stylesheet not enough?
   <details><summary>Answer</summary>They check what was written, not what was rendered. A font can fail to load and fall back, content can overflow a container, a sticky bar can cover a control, and two elements can misalign by a few pixels, all with every test green. Only a capture of the real screen at the required widths and themes shows these.</details>
5. Component adoption rises from 60% to 85% in a quarter while labelled exceptions triple. How do you read that?
   <details><summary>Answer</summary>The system is being used more, and it is failing to fit more often. Adoption may have been pushed as a target, forcing components into places they do not suit. Read the exceptions by reason and team: repeated exceptions of one kind point to a missing variant or component. Fix those through the contribution path, and pair adoption with outcome measures so that it is not optimized alone.</details>
