# Interface Design

This book teaches user interface (UI) and user experience (UX) design from first principles: how people see and decide, how to turn a problem into a screen, and how to keep a whole product consistent after the first screen ships. It is written for engineers who want to design well, for designers who want to work in code and systems, and for anyone aiming at senior and staff product design or design engineering roles. Its position is firm: every decision on a screen has a reason you can state and a check that could prove it wrong. Every chapter's exercise adds one document to the design file for Fernhill Clinic, a mock customer you carry through the whole book.

## What you will be able to do

- Explain why a screen works or fails, using perception, memory, and motor limits instead of taste.
- Frame a problem from evidence, then design the layout, states, flows, and words that solve it.
- Meet accessibility requirements by construction and verify them with a keyboard, a screen reader, and automated checks.
- Build a design system: tokens, components, stories in Storybook, and tests that catch a visual or behavioral regression.
- Keep many people and AI agents consistent with a written standard, lint rules, and review, and present the work in a portfolio and an interview loop.

## Ways through this book

Reading every chapter and doing each exercise takes roughly eight weeks at six to eight hours a week.

- **The whole craft, in order** (about eight weeks): [Chapter 1: The Work and the Bar](01-the-work-and-the-bar/README.md) through [Chapter 12: Portfolio and Interviews](12-portfolio-and-interviews/README.md).
- **An engineer who has to design a screen this month** (about two weeks): [Chapter 2: How People See and Decide](02-how-people-see-and-decide/README.md), [Chapter 4: Layout, Type, and Color](04-layout-type-and-color/README.md), [Chapter 5: States, Flows, and Words](05-states-flows-and-words/README.md), and [Chapter 6: Accessibility](06-accessibility/README.md).
- **Building or repairing a design system** (about three weeks): [Chapter 8: Design Systems](08-design-systems/README.md), [Chapter 9: Storybook](09-storybook/README.md), [Chapter 10: Testing Designs](10-testing-designs/README.md), and [Chapter 11: Consistency at Scale](11-consistency-at-scale/README.md), reading Chapter 4 first if tokens are new to you.
- **Preparing for a senior design loop** (about two weeks): [Chapter 1: The Work and the Bar](01-the-work-and-the-bar/README.md), [Chapter 3: Research and Problem Framing](03-research-and-problem-framing/README.md), [Chapter 7: The Design Process](07-the-design-process/README.md), and [Chapter 12: Portfolio and Interviews](12-portfolio-and-interviews/README.md).

Studying a website for a real project? Start with the [Website Design Catalog](13-website-design-catalog/README.md). It pairs public examples with exercises for portfolios, marketing pages, and product interfaces.

## Before you start

You need no design training. Chapters 8 through 11 assume you can read HTML, CSS, and a React component; [*Programming and Algorithms*](../programming-and-algorithms/README.md) covers the language basics. The testing chapters build on [Testing](../software-engineering/03-testing/README.md) in *Software Engineering*, and the experiment arithmetic in Chapter 10 uses [Hypothesis tests](../mathematics/13-probability-statistics/06-hypothesis-tests.md) in *Mathematics*. Any drawing tool works for the exercises, including paper; the book does not depend on Figma or any other product. Tool versions and pay figures were checked on December 1, 2026 and change often, so recheck them before you rely on one.

New to these books? [How to read these books](../../references/how-to-read.md) explains how sections, review questions, and solutions work.

## The Fernhill Clinic brief

Fernhill Clinic is a fictional physiotherapy clinic with three practitioners and one front desk. Every number below is invented for the exercises.

| Fact | Value |
|---|---|
| **Appointments a week** | About 180 |
| **How patients book today** | 62% by phone call, 30% at the desk after a visit, 8% through a web form that sends an email |
| **Patients** | Median age 54; many are in pain, on a phone, and using one hand |
| **No-show rate** | 14% of appointments |
| **Front desk** | One receptionist on a desktop computer, on the phone for about three hours a day |
| **The owner's request** | "Let patients book and reschedule online, and cut the no-shows." |

You will design two surfaces: a booking flow that a patient uses on a phone, and a schedule that the receptionist uses on a desktop. Keep every exercise document in one folder, the **design file**. By the last chapter it holds a brief, research notes, tokens, flows, an accessibility review, a handoff specification, stories, a test plan, a written standard, and a case study.
