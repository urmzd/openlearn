# Portfolio and Interviews

Everything in this book so far makes you better at the work. This chapter is about being recognized for it: showing your reasoning to people who have forty minutes to decide whether to trust you with an ambiguous problem. The skills are related to design and are not the same thing. Strong designers fail hiring loops every week because their portfolio shows what they made and hides how they decided.

The gap is the one from [The Work and the Bar](../01-the-work-and-the-bar/README.md). Senior and staff roles pay for judgment under ambiguity, and a gallery of finished screens gives no evidence of judgment. The interviewer cannot tell whether the good screen came from you, from the design system, from a strong manager, or from luck. A case study, an app critique, and a design exercise are three ways of making your reasoning observable. Prepare for them as such.

> **Learning objectives**
> - Write a case study that shows the problem, the options, the decision, the evidence, and what you would change.
> - Present systems work, such as tokens, components, standards, and tests, whose results are not a screen.
> - Describe the stages of a product design interview loop and the skill each one assesses.
> - Run a structured app critique and a design exercise aloud.

## Before you begin

You should have the full Fernhill design file from the earlier chapters; this chapter turns it into a case study. For the engineering side of design engineer loops, use [*Interview Preparation*](../../interview-preparation/README.md). Loop formats differ by company and change often. Treat the descriptions here as the common shape, and ask the recruiter for the exact stages.

## What the reviewer is looking for

A hiring manager reading a portfolio is answering one question: if I give this person a vague, important problem, what will happen? Every part of a loop is a different angle on that question, and the four skills from Chapter 1 are the scoring sheet.

| Skill | The reviewer looks for | Weak signal | Strong signal |
|---|---|---|---|
| **Product judgment** | Did you solve the right problem? | "I was asked to redesign the dashboard" | A problem statement with a measure; things you chose not to build |
| **Interaction design** | Does it work in every state? | Only the ideal screen | The empty, error, and loading states; a flow with failure branches |
| **Visual design** | Is the hierarchy deliberate? | Decoration; trendy styling | The same quality in a dense table as in a marketing page |
| **Systems thinking** | Does it scale beyond you? | One-off screens | Tokens, components, a standard, adoption numbers |

Two further signals run through all four. **Evidence**: you measured or observed something, and you report the result even where it disappointed. **Ownership of tradeoffs**: you can say what the design is bad at, and why you accepted that.

Level expectations follow the table in Chapter 1. For a mid-level role, a reviewer wants complete, well-crafted features. For senior, they want one or two cases where you were given a problem, framed it, and can show an outcome. For staff, they want evidence that other people's work improved because of yours.

## The case study

A **case study** is a short account of one project that makes your decisions visible. Three or four of them make a portfolio. More dilutes it; reviewers read the first two.

### Structure

```markdown
# <Outcome in one line, with a number if you have one>

## Context
<Company, product, team, your role, and the time it took. Two sentences.>

## Problem
<The problem statement. Who could not do what, the evidence, the measure and target.>

## Constraints
<What could not change: time, technology, people, policy.>

## Options
<Two or three structurally different approaches, each with what it was good and bad at.>

## Decision
<What you chose and why. What you gave up.>

## The design
<The flow, the key screens, the states. Real product, not only mockups.>

## Result
<What happened to the measure. What you observed in testing. What surprised you.>

## What I would change
<What you got wrong, or would do with more time.>
```

Five rules decide whether it works.

**Lead with the outcome.** The title states what changed, such as "Phone bookings fell from 62% to 31% of all bookings", not "Clinic booking redesign". A reviewer who reads only the title and the first image should still learn what changed.

**Say "I" precisely.** State what you did and what others did. "I ran the interviews and designed the flow; a researcher sized the problem; two engineers built it" is more credible than "I", and far more credible than "we" throughout, which leaves the reviewer unable to find you.

**Show the options you rejected.** This is the clearest evidence of judgment available on a page. One paragraph and a sketch for each is enough.

**Show the unglamorous states.** One image of the error state, with a sentence on why it says what it says, demonstrates more interaction skill than five images of the ideal screen.

**Include what went wrong.** A section that says "the first version raised no-shows, and here is what we learned" shows that you measure and that you can be trusted to report. Reviewers know every project has one; its absence reads as either inexperience or concealment.

### A worked outline

Your design file already contains the Fernhill case. Map it:

| Section | From the design file |
|---|---|
| Problem | `design-brief.md` and the problem statement in `brief.md` |
| Evidence | `interviews.md`: the engaged line, the lost day, the walk-in clinic |
| Options | `options.md`: calendar, next free times, preference then suggestions |
| Decision | `decision.md`, including the evidence that would reverse it |
| The design | `flows.md`, `states.md`, the stories from `storybook.md` |
| Result | `usability-findings.md`: task success before and after your fixes |
| What I would change | The unpredicted problems from `heuristics.md` |

A practice project is acceptable in a portfolio when it is labelled as one and when it contains real evidence, such as the interviews and usability sessions you ran. An unlabelled invention with made-up metrics is worse than no case at all. Never present an invented number as a result.

### Confidentiality

Much real work is under a confidentiality agreement. Remove what the agreement covers and keep the reasoning. You can usually describe the problem type, your process, and the direction and rough size of the result ("a double-digit drop in support contacts") without revealing figures or unreleased screens. Say that details were removed, and why. Reviewers respect that, and they notice when a candidate shares something they clearly should not.

## Presenting systems work

Tokens, component APIs, lint rules, and standards are the most valuable work in this book and the hardest to show, because the result is the absence of problems across screens you did not draw. Give it the same structure as any case, and make the invisible visible with four kinds of evidence.

- **Before and after at scale.** An [interface inventory](../11-consistency-at-scale/README.md#review-and-audits) showing nineteen button styles, and the same inventory a year later showing three.
- **Numbers from the codebase.** Raw color values from 900 to 0. Component adoption from 40% to 85%. Time to build a standard form from two days to two hours.
- **The decision inside the artifact.** A component API with the props you refused to add, and why. A token rename that made a dark theme possible. This is where systems judgment shows.
- **Other people's outcomes.** A feature another team shipped faster or more accessibly because of the system. At staff level this is the main evidence.

### Reasoning check

A candidate for a staff role presents three case studies. Each is a well-designed feature they drew themselves, with good results. Predict the reviewer's concern, and say what the candidate should add.

The cases show senior-level work three times. Nothing shows impact beyond the candidate's own screens, which is the definition of the staff level. The reviewer will worry that the candidate scales by working more, not by raising the standard. The candidate should replace one case with systems work: a standard they wrote and how it changed other designers' output, a component or pattern adopted across teams, or a critique practice they started, each with evidence from other people's work.

## The loop

Product design loops at large technology companies usually have five kinds of stage. Names vary.

| Stage | Length | Format | Assesses |
|---|---|---|---|
| **Recruiter and hiring manager screens** | 30 to 45 min | Conversation; a short walkthrough of one project | Level fit, communication, motivation |
| **Portfolio presentation** | 45 to 60 min | You present two case studies to a panel, with questions | All four skills on real work; evidence; ownership |
| **App critique** | 45 min | You assess an existing, well-known app aloud | Product judgment and interaction design, unprepared |
| **Design exercise** | 45 to 60 min | A whiteboard problem, solved aloud with an interviewer | Framing, structure, and collaboration under ambiguity |
| **Cross-functional and behavioral** | 45 min each | Conversations with an engineer, a product manager, a researcher | How you work with others; conflict; feedback |

![A typical design loop: recruiter and hiring manager screens, portfolio presentation, app critique, design exercise, then cross-functional and behavioral interviews, each with its length.](diagrams/design-loop.svg)

Design engineer loops add or substitute coding stages: building a component from a specification, often with attention to states, keyboard behavior, and motion, and a review of code you have written. Some companies replace the live exercise with a take-home task. If you are given one, agree its size in hours beforehand and stop at that size.

### The portfolio presentation

Pick two cases that differ: for example one user-facing flow and one piece of systems work, or one large project and one small, sharp one. Plan about fifteen minutes each and leave the rest for questions, because the questions are where most of the assessment happens.

Structure each one as the case study is structured, and state the outcome in the first minute. Expect and prepare for these:

- What was the hardest tradeoff, and what did you give up?
- What did the research change about your plan?
- What would you do differently?
- What did the engineers push back on, and what did you do?
- How do you know it worked?

Answer the question asked, briefly, then stop. A common failure is to treat each question as an invitation to resume the presentation.

### The app critique

An **app critique** asks you to open a familiar product and evaluate it aloud. It tests whether you can see the decisions behind a screen and the reasons for them. The failure mode is a list of personal likes and dislikes. Use a structure, the same one as the five questions:

1. **Who is this for, and what is the business trying to achieve?** State your assumptions.
2. **What is the primary job of this screen?** Is the hierarchy consistent with that job?
3. **Walk one task.** Narrate the flow, the states you can reach, the feedback, the words.
4. **Name what works and the principle behind it.** "The bottom bar keeps the four main destinations in thumb reach, which is Fitts's law at work."
5. **Name what fails, the effect on the person, and why the team may have accepted it.** "The feed opens with a promotion. That delays the task I came for, and it probably serves a revenue goal."
6. **Propose one change and say how you would test it.**

Step 5 separates levels. A junior candidate says the promotion is bad. A senior candidate recognizes that someone chose it against a goal, names the tradeoff, and proposes a way to serve both.

Practice on a different app each day for two weeks, out loud, with a timer. Critique gets fluent with repetition, and reading about it does not substitute.

### The design exercise

A **design exercise** gives you a deliberately vague prompt: "Design a way for a clinic's patients to reschedule." The interviewer is watching your process, and a beautiful screen at the end is neither expected nor sufficient. A reliable order for 45 minutes:

| Minutes | Do |
|---|---|
| 0 to 8 | **Frame.** Ask who, where, on what device, and why now. State assumptions aloud and write them down. Agree on the goal and a measure. |
| 8 to 12 | **Map the task.** The steps today and where they break. Choose which break to solve. |
| 12 to 20 | **Diverge.** Sketch three structurally different approaches. Name what each is good and bad at. |
| 20 to 23 | **Converge.** Choose one, aloud, against the goal. |
| 23 to 38 | **Detail the main flow.** Screens as rough boxes with real words. Then the states: empty, error, slow, slot taken. |
| 38 to 45 | **Close.** Risks, what you would test first and how, and what you left out. |

Three behaviors carry the most weight. Do not start drawing in the first five minutes. Treat the interviewer as a colleague: ask them questions, and use what they say, because many are instructed to hold constraints back until asked. And when they challenge a decision, consider it honestly. "That is a fair point; it changes my choice because..." scores far higher than a defense.

This is the whole book compressed into three quarters of an hour: the five questions, the task table, diverge and converge, the state matrix, and a test plan.

### Cross-functional and behavioral interviews

These ask for past events: a disagreement with an engineer, feedback that was hard to hear, a project that failed. Prepare six stories in advance, each with the situation, what you did, the result, and what you learned, and choose them to cover conflict, failure, influence without authority, and working under ambiguity. Use real ones. Interviewers ask follow-up questions that invented stories do not survive.

## Evaluating the offer

Compare offers on the terms from [The Work and the Bar](../01-the-work-and-the-bar/README.md#what-the-bar-pays): level first, then base salary, stock grant and vesting schedule, and bonus, each separately. The level matters more than a modest difference in pay, because it sets your scope and the starting point for every later raise. Ask what the work will be in the first six months and who decides it. A senior title on a team where designers are handed finished specifications is a mid-level job at a senior price, and it will not develop the judgment the next role requires.

## Where this leads

This is the last chapter. The design file you have built is a complete worked example of the craft: a framed problem, evidence, a visual system, states and flows, an accessibility review, a handoff, a design system with stories and tests, a standard, and a case study. Keep it. Then do it again on a real problem with real users, which is the only step this book cannot do for you.

To go deeper in the engineering that sits under interface work, continue with [*Software Engineering*](../../software-engineering/README.md) for testing, review, and documentation, and [*Programming and Algorithms*](../../programming-and-algorithms/README.md) for the languages.

### Further reading

- Julie Zhuo, [*The Making of a Manager*](https://www.juliezhuo.com/book/manager.html), for how design work is evaluated from the other side of the table (commercial book).
- Jared Spool, [The Redesign of the Design Process](https://articles.centercentre.com/the-redesign-of-the-design-process/) (free).
- Joseph Zhang, [joseph.cv](https://joseph.cv/), a portfolio that shows the real product first and keeps each case to one screen (free).

## Exercise

**Scenario.** Turn the Fernhill design file into interview material, and rehearse.

Add to the design file:

1. **`case-study.md`**: the Fernhill case in the structure above, in at most 800 words and eight images. Label it as a practice project. Use only results you actually observed.
2. **`systems-case.md`**: a second, shorter case on your tokens, components, stories, lint rules, and standard, using at least two of the four kinds of evidence.
3. **`critiques.md`**: written notes from three app critiques of real products, each following the six steps and done aloud in under fifteen minutes.
4. **`exercise.md`**: your notes and sketches from one timed 45-minute design exercise on a prompt you have not seen before, with a paragraph on where you ran out of time.

### Done when

- The case study's title states an outcome, and its first image shows the real design.
- It contains rejected options, at least one non-ideal state, and a "what I would change" section.
- Every use of "I" names something you did yourself.
- Each critique names at least one tradeoff the product's team probably made on purpose.
- Someone who has not seen the project can read the case study in five minutes and tell you what the problem was and what you decided.

## Key terms

- **Portfolio**: a small, selected set of case studies that shows how a designer frames problems, decides, and delivers outcomes.
- **Case study**: a short account of one project that makes the designer's decisions visible: the problem, the options, the choice, the evidence, and what they would change.
- **Interview loop**: the full sequence of interviews a company runs for a role, each stage assessing a different skill.
- **Portfolio presentation**: an interview stage in which a candidate presents case studies to a panel and answers questions on their decisions.
- **App critique**: an interview stage in which a candidate evaluates an existing product aloud, naming what works, what fails, and the tradeoffs behind both.
- **Design exercise**: an interview stage in which a candidate works through a vague design problem aloud, assessed on framing, structure, and collaboration.

## Summary

- A portfolio is evidence of judgment. Finished screens alone cannot show it.
- Write three or four case studies that lead with the outcome and show the problem, the rejected options, the decision, the result, and what you would change.
- Present systems work with inventories, codebase numbers, the decisions inside the artifacts, and other people's outcomes.
- Each loop stage tests a skill: the presentation tests real work, the critique tests seeing tradeoffs, the exercise tests framing under ambiguity.
- In an exercise, frame before drawing, diverge before converging, and treat the interviewer as a colleague.

## Review questions

1. A case study is titled "Dashboard redesign" and opens with six polished screens. What can a reviewer not tell from it, and how would you restructure the opening?
   <details><summary>Answer</summary>They cannot tell what problem it solved, whether it worked, or which decisions were the designer's. Retitle it with the outcome, such as "Cut time to find an overdue invoice from 90 to 20 seconds", then open with two sentences of context and the problem statement, and show one image of the real product. The polished screens come later, alongside the options that were rejected.</details>
2. Why include a "what I would change" section when it draws attention to your mistakes?
   <details><summary>Answer</summary>Because every real project has mistakes, and reviewers know it. The section shows that you measured the result, noticed what fell short, and can report it plainly, which is the behavior a team needs from someone trusted with ambiguous problems. Leaving it out suggests either that you did not look or that you will not say.</details>
3. In an app critique, you notice that a shopping app hides the search field behind an icon. Give a junior-level and a senior-level comment.
   <details><summary>Answer</summary>Junior: "Search should be a visible field; hiding it is bad." Senior: "Search is behind an icon, which adds a step for people who know what they want. The team probably chose it to give the home screen to recommendations, which serve discovery and revenue. I would test showing the field for returning customers, measuring search use and conversion, with browsing as a guardrail." The second names the tradeoff and proposes a test.</details>
4. In a 45-minute design exercise, a candidate starts sketching a screen in the second minute. What have they skipped, and what is the likely cost?
   <details><summary>Answer</summary>Framing: who the person is, the situation, the goal, the measure, and the constraints the interviewer was holding back. The likely cost is a detailed answer to a question nobody asked, with no criterion for choosing between options. Interviewers score the process, so skipping the framing fails the part being assessed even if the screen is good.</details>
5. How should a candidate for a staff role show impact that is not a screen?
   <details><summary>Answer</summary>With evidence at scale and from other people's work: an interface inventory before and after, codebase numbers such as raw values removed or component adoption, the decision inside an artifact such as the props a component refuses, and a feature another team shipped faster or more accessibly because of the system or standard.</details>
