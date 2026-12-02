# The Work and the Bar

An interface is the part of a product that a person sees and operates. Designing one looks like drawing, and people new to the field often conclude that the job is to make screens look good. That belief caps a career early. The people paid the most in this field are paid for decisions: which problem to solve, what to leave out, what a person should do next, and how a hundred screens stay coherent when thirty people build them. Drawing is how those decisions become visible.

This chapter defines the work, separates its skills, and describes what changes between a junior and a staff designer. It also gives you the habit that the rest of the book builds on: five questions you ask of every screen before you draw it.

> **Learning objectives**
> - Distinguish UI from UX and name the four skills an interface designer is assessed on.
> - Describe what changes in scope, ambiguity, and evidence between junior, senior, and staff levels.
> - Read a compensation figure correctly: base, stock, bonus, level, and location.
> - Apply the five questions to a screen and write a problem statement that a design can fail.

## Before you begin

This chapter assumes nothing. The primary reference is [*The Design of Everyday Things*](https://jnd.org/books/the-design-of-everyday-things-revised-and-expanded-edition/) by Don Norman, chapters 1 and 2. Read the [Fernhill Clinic brief](../README.md#the-fernhill-clinic-brief) before the exercise.

## UI, UX, and what a design is

Two terms cause most of the confusion.

**User experience (UX)** is everything that happens to a person while they try to get something done with a product: whether they find the feature, whether they understand it, how long it takes, what happens when it fails, and how they feel afterwards. **User interface (UI)** is the set of things on the screen that the person perceives and operates: text, controls, layout, color, and motion.

The UI is the only part of the experience that the person touches, so the two cannot be separated in practice. A beautiful booking form that asks for a referral number most patients do not have is a UX failure with good UI. A correct flow rendered in 11-pixel gray text is a UI failure that becomes a UX failure, because nobody can read it.

A **design** is a set of decisions with reasons. The picture is the record of those decisions. This definition matters because it tells you how to evaluate a design: ask what was decided, why, and what evidence would show the decision was wrong. "It looks clean" is an opinion about the picture. "The primary action is the only filled button, so a patient who scans the screen for two seconds finds it" is a decision with a reason and a test.

## The four skills

Hiring loops and promotion cases at large companies assess roughly the same four skills, under different names.

| Skill | The question it answers | Evidence of it |
|---|---|---|
| **Product judgment** | Is this the right problem, and the right amount of solution? | A problem statement with a measure, options considered and rejected, features removed |
| **Interaction design** | How does it work, in every state, including when it fails? | Flows, state matrices, error handling, sensible defaults |
| **Visual design** | Can a person see the structure and the next action at a glance? | Hierarchy, spacing, type, color, and consistency that hold up at real sizes |
| **Systems thinking** | Does this decision still work for the next fifty screens and the next ten people? | Tokens, components, a written standard, tests |

A fifth skill, communication, decides whether any of the four reach the product. A design that the engineer misreads ships as a different design.

A **design engineer** holds the same four skills and also writes production interface code. The role exists because the last tenth of quality, the spacing, the focus order, the loading state, the transition, lives in code and is lost in translation when the designer cannot reach it. Chapters 8 through 11 are the design engineer's half of this book.

## What changes with level

Levels differ by scope and ambiguity, not by how polished the screens are. A staff designer's mockups are often rougher than a junior's, because the staff designer is spending the time on which mockup to make.

| Level | Given | Produces | Judged on |
|---|---|---|---|
| **Junior** | A defined screen and a design system | That screen, correct in its states | Craft and reliability within a known pattern |
| **Mid** | A defined feature | The flow, its edge cases, and a handoff engineers can build from | Completeness; few surprises in build |
| **Senior** | A problem ("patients do not rebook") | The framing, the options, the chosen design, and evidence that it worked | The outcome, and the reasoning behind the tradeoffs |
| **Staff** | An area ("everything a patient sees") | The standard others design within, and the few decisions that shape many features | Quality of work the staff designer did not personally draw |

Read the "Given" column from top to bottom. The input gets vaguer at each level. The step from mid to senior is the step from being handed a solution to being handed a problem. The step from senior to staff is the step from solving a problem to setting the conditions under which other people solve problems well. That second step is why the second half of this book is about systems, tests, and standards.

### What the bar pays

This book uses $300,000 a year as a marker because it is roughly what the senior level pays in total at the largest United States technology companies. The figures below are averages from [Levels.fyi](https://www.levels.fyi/), a site of self-reported compensation, read on December 1, 2026.

| Company and level | Rough equivalent | Average total compensation | Of which base salary |
|---|---|---|---|
| [Meta product designer](https://www.levels.fyi/companies/meta/salaries/product-designer), IC4 | Mid | About $259,000 | Not checked |
| [Google product designer](https://www.levels.fyi/companies/google/salaries/product-designer), L5 | Senior | About $315,000 | About $205,000 |
| Meta product designer, IC5 | Senior | About $320,000 | About $214,000 |
| Google product designer, L6 | Staff | About $454,000 | About $243,000 |

![Average total pay by level: about $259,000 for Meta IC4, $315,000 for Google L5, $320,000 for Meta IC5 and $454,000 for Google L6, with the base salary shown where it was checked and a line at $300,000.](figures/pay-by-level.svg)

Read these numbers with four cautions. First, **total compensation** is base salary plus stock plus bonus; at these levels roughly a third is stock, whose value moves with the share price. Second, the data is self-reported by people who chose to report, and it skews toward expensive cities. Third, different snapshots of the same page differed by tens of thousands of dollars during this check. Fourth, these are a small number of employers at the top of the market; most design jobs, including most good ones, pay less.

The useful conclusion is structural. The pay step from mid to senior lines up with the step from "given a feature" to "given a problem." Nobody is paid $300,000 for drawing screens faster. They are paid for being trusted with an ambiguous problem and for being right about it often enough, with evidence.

## The five questions

Before you draw anything, answer five questions in writing. They are the smallest complete framing of a screen, and each later chapter deepens one of them.

1. **Who is here, and in what condition?** Name the person, the device, and the situation. "A patient with back pain, on a phone, standing, using one thumb" predicts different decisions than "a user."
2. **What do they want next?** One primary action per screen. If you cannot name it, the screen has no job yet.
3. **What must they know to do it?** List the facts required for the action and nothing else. Every other fact is a candidate for removal or for a later screen.
4. **What can go wrong?** No slots left, a dropped connection, a mistyped phone number, a double tap. Each one is a state you must design ([Chapter 5](../05-states-flows-and-words/README.md)).
5. **How will we know it worked?** A measure and a target, decided before the design exists ([Chapter 3](../03-research-and-problem-framing/README.md) and [Chapter 10](../10-testing-designs/README.md)).

### A worked example

Take the first screen of Fernhill's booking flow.

| Question | Answer |
|---|---|
| Who is here? | A returning patient, median age 54, on a phone, possibly in pain, often between other tasks |
| What do they want next? | To choose a time they can attend |
| What must they know? | Which practitioner, which days have free slots, how long the visit is, and what it costs if that varies |
| What can go wrong? | No slots this week; the slot is taken while they decide; they do not know their practitioner's name |
| How will we know? | Share of started bookings that finish, and median time from open to confirmed |

Now look at what the answers rule out. A screen that opens with a clinic photograph, a paragraph of welcome text, and a "Learn more" button answers none of the five. A screen that opens with account creation answers a question the patient did not ask, and puts the clinic's need ahead of the patient's. The five questions did not produce a layout, but they removed most of the bad ones.

### Reasoning check

Before reading on, predict: the owner asks for a "Our team" section with practitioner biographies on the first booking screen. Which of the five questions decides whether it belongs?

The third one. A biography belongs if the patient needs it to choose a time. A returning patient already has a practitioner, so for them it is noise that pushes the slots down the screen. A new patient may need help choosing a practitioner, but needs one line about specialty, not a biography. The decision is to show one line per practitioner only when the patient has no practitioner yet, and to link the full biography. The reasoning matters more than the verdict: you can now defend the decision to the owner in terms of the patient's task, and you know what evidence would change it (new patients abandoning at practitioner choice).

## A problem statement a design can fail

The fifth question needs a written form. A **problem statement** names the person, the obstacle, the consequence, and the measure:

```markdown
<Person> cannot <do the thing> because <obstacle>,
which causes <consequence for them and for the business>.
We will know we solved it when <measure> moves from <baseline> to <target>
within <time>, without <guardrail> getting worse.
```

For Fernhill:

```markdown
Returning patients cannot book outside desk hours because booking needs a phone call,
which causes delayed treatment and three hours of receptionist phone time a day.
We will know we solved it when online bookings rise from 8% to 50% of all bookings
within three months, without the no-show rate rising above 14%.
```

Three properties make this statement useful. It can fail: 20% after three months is a miss, and you will know. It has a **guardrail**, a second measure that must not get worse, which stops you from winning the first number by harming something else (easy booking can raise no-shows). And it contains no solution. "Build a booking app" is absent, which leaves room for the possibility that the best first step is a text message with a rebooking link.

Compare a statement that cannot fail: "Make booking easier and more modern." No design is ever wrong against that sentence, so no design is ever right against it either, and every review of it becomes an argument about taste.

## Where this leads

The five questions map onto the book. [How People See and Decide](../02-how-people-see-and-decide/README.md) explains the limits behind questions one and three. [Research and Problem Framing](../03-research-and-problem-framing/README.md) replaces your guesses about the person with evidence. The design chapters answer questions two through four, and [Testing Designs](../10-testing-designs/README.md) answers the fifth. [Portfolio and Interviews](../12-portfolio-and-interviews/README.md) returns to levels and shows how each loop stage tests one of the four skills.

For how engineering organizations describe scope at each level, compare [Engineering at Scale](../../software-engineering/02-engineering-at-scale/README.md) in *Software Engineering*; the pattern of rising ambiguity is the same.

### Further reading

- Don Norman, [*The Design of Everyday Things*](https://jnd.org/books/the-design-of-everyday-things-revised-and-expanded-edition/), revised edition, chapters 1 and 2 (commercial book).
- Steve Krug, [*Don't Make Me Think, Revisited*](https://sensible.com/dont-make-me-think/) (commercial book; short, and the best first book on usability).
- Karri Saarinen, [Every feature should earn its place](https://karrisaarinen.com/posts/every-feature-should-earn-its-place/) (free).

## Exercise

**Scenario.** You have the [Fernhill Clinic brief](../README.md#the-fernhill-clinic-brief) and the owner's request: "Let patients book and reschedule online, and cut the no-shows."

Start the design file with one document, `brief.md`, in three parts:

1. **The five questions**, answered twice: once for the patient's booking screen and once for the receptionist's schedule.
2. **Two problem statements** in the template above: one for booking and one for no-shows. Use numbers from the brief as baselines and choose your own targets.
3. **A list of assumptions**: every claim in parts 1 and 2 that you made up or inferred. You will test them in Chapter 3.

### Done when

- Each screen has exactly one primary action.
- Each problem statement has a baseline, a target, a time, and a guardrail, and contains no solution.
- At least five assumptions are listed, and each could be shown false by something a patient or the receptionist says or does.

## Key terms

- **User experience (UX)**: everything that happens to a person while they try to get something done with a product, including finding, understanding, completing, and recovering from failure.
- **User interface (UI)**: the text, controls, layout, color, and motion that a person perceives and operates on a screen.
- **Design engineer**: a person who holds interface design skills and also writes production interface code, so that detail survives from the design into the product.
- **Problem statement**: a written statement of who cannot do what, why, with what consequence, and which measure with a baseline and target will show it is solved.
- **Guardrail metric**: a second measure that must not get worse while the main measure improves, used to stop a design from winning one number by harming another.
- **Total compensation**: yearly pay counted as base salary plus stock plus bonus; the figure usually quoted for senior technology roles.

## Summary

- A design is a set of decisions with reasons; the picture is the record.
- UX is the whole attempt to get something done; UI is the part the person touches. Each can fail the other.
- Four skills are assessed: product judgment, interaction design, visual design, and systems thinking. Communication carries them.
- Levels rise with scope and ambiguity. Senior means being given a problem; staff means setting the standard others work within.
- Answer the five questions and write a problem statement that can fail before you draw.

## Review questions

1. A teammate says a redesign "feels much cleaner." Rewrite the claim so that it can be tested.
   <details><summary>Answer</summary>Name the decision, the reason, and the check. For example: "The screen now has one filled button, so a first-time patient should find the primary action faster. We test it by asking five patients to book and timing how long they take to tap it, against the old screen." A feeling about the picture has become a prediction about behavior.</details>
2. Why does the input get vaguer as the level rises, and what does that imply for how you prepare for a senior role?
   <details><summary>Answer</summary>A junior is given a screen, a senior a problem, a staff designer an area. Each step transfers a decision from the manager to the designer: first how to solve it, then what to solve. Preparing for senior roles therefore means practicing framing and evidence (problem statements, options, measures), not only producing more polished screens.</details>
3. A problem statement reads: "Patients find the booking page confusing, so we will redesign it with a calendar view." Name two faults.
   <details><summary>Answer</summary>It contains a solution (a calendar view), which closes off alternatives before the problem is understood. It also has no measure, baseline, target, or guardrail, so no outcome can show the redesign failed.</details>
4. Online bookings reach 55% of all bookings, but the no-show rate rises from 14% to 21%. Did the design succeed?
   <details><summary>Answer</summary>Not against the stated problem. The main measure passed its target and the guardrail failed. The honest report is that booking is solved and attendance got worse, probably because booking became cheap to make and easy to forget. The next step is to work on the guardrail (reminders, easy rescheduling), not to declare success.</details>
5. Total compensation is quoted as $320,000 with a base salary of $214,000. What is the rest, and why does it matter when comparing offers?
   <details><summary>Answer</summary>About $106,000 is stock and bonus. Stock is granted over several years and its value moves with the share price, so two offers with the same total can differ a lot in guaranteed pay. Compare base, the stock grant and its vesting schedule, and bonus separately, at the same level and location.</details>
