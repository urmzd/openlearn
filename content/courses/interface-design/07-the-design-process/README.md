# The Design Process

The earlier chapters each gave you a tool: a framing, a set of limits, a brief, a visual system, a state matrix, an accessibility review. This chapter is about the order in which you use them, and about the parts of the work that involve other people: showing unfinished ideas, taking criticism, recording decisions, and handing a design to the person who will build it.

A design process exists to manage one risk, which is spending a lot of effort on the wrong thing. Every method in this chapter is a way to learn something for less than it would cost to build. The shape is always the same: produce several cheap options, find out which is best, commit, and only then spend effort on detail.

> **Learning objectives**
> - Explain why design alternates between widening and narrowing, and recognize which mode a situation calls for.
> - Choose the fidelity of a sketch or prototype from the question it has to answer.
> - Give and receive critique against a stated goal, and record the outcome as a decision.
> - Write a handoff specification that an engineer can build from without a meeting.

## Before you begin

You should have a [design brief](../03-research-and-problem-framing/README.md#the-design-brief) and the screens, states, and flows from Chapters 4 and 5. The primary reference is the Design Council's [Double Diamond](https://www.designcouncil.org.uk/our-resources/the-double-diamond/) (free). A supplement is [*Discussing Design*](https://www.oreilly.com/library/view/discussing-design/9781491902394/) by Adam Connor and Aaron Irizarry (commercial book), on critique.

## Diverge, then converge

The Design Council's Double Diamond describes design as two rounds of widening and narrowing.

```text
        PROBLEM                          SOLUTION
   widen        narrow              widen        narrow
  Discover  ->  Define    ->       Develop  ->  Deliver
 (research)    (brief)            (options)   (one design, built)
```

![The Double Diamond: Discover widens and Define narrows to the brief for the problem; Develop widens to options and Deliver narrows to one built design.](figures/double-diamond.svg)

To **diverge** is to produce options without judging them. To **converge** is to judge them and choose. The first diamond does this for the problem and ends in the brief ([Research and Problem Framing](../03-research-and-problem-framing/README.md)). The second does it for the solution and ends in something built.

The diagram is tidy and real work is not; you will loop back. Its value is as a diagnostic. Two failures account for most wasted design effort, and each is a skipped half of a diamond.

- **Converging too early.** The first idea is drawn in detail, and the team reviews its colors. Nobody generated alternatives, so nobody knows whether a much better structure existed. A first idea is usually the most obvious one, which is the one a competitor already shipped.
- **Never converging.** Options multiply, every review adds another, and no one decides. This feels like thoroughness. It is the absence of a criterion, which the brief was supposed to supply.

A practical rule for the second diamond: make at least three structurally different options before refining any. Structurally different means a different arrangement of the task, not a different shade of the same layout. For Fernhill's booking: a calendar month view, a list of the next free times in order, and a single question ("When suits you? Mornings, afternoons, or any time this week") followed by three suggested slots.

## Fidelity follows the question

**Fidelity** is how closely a representation of a design resembles the finished product. The mistake is to treat higher fidelity as better. Fidelity costs time, and it also changes the feedback you receive: show a polished mockup and people comment on the polish.

| Form | Cost | Answers | Does not answer |
|---|---|---|---|
| **Sketch** on paper | Minutes | Is this arrangement of the task sensible? Which of five structures is worth pursuing? | Anything about detail |
| **Wireframe**: boxes and real text, no styling | An hour | Is the content right and in the right order? Is anything missing? | How it feels to use |
| **Mockup**: final visual design, static | Hours | Hierarchy, type, color, spacing | Behavior, timing, real data |
| **Prototype**: clickable, in a design tool | Hours to a day | Can a person get through the flow? Where do they hesitate? | Real data, performance, edge cases |
| **Coded prototype**: in the real stack, with real or realistic data | A day or more | Timing, responsiveness, the partial and error states, accessibility | Nothing, but it is the most expensive |

Choose the cheapest form that can answer the question you have now. Deciding between three structures takes three sketches, not three mockups. Deciding whether patients understand the rescheduling flow takes a clickable prototype and five people ([Testing Designs](../10-testing-designs/README.md)).

Two rules about content apply at every level. **Use real text**, never placeholder Latin: placeholder text hides the cases where the real label is three times as long. And **use real data**, including the awkward records: the practitioner with a hyphenated double surname, the day with no free slots.

### Prototype in code when behavior is the question

Static mockups cannot show a loading state arriving, a list reflowing at 200% zoom, a focus order, or how a transition feels. For interfaces where the behavior is the design, a coded prototype in the real components is often faster than drawing every state by hand, and nothing is lost in translation. This has become cheaper as code generation has improved, which shifts the designer's effort from producing screens to judging them. The judgment still needs everything in the earlier chapters: a generated screen has to be checked against the five questions, the state matrix, and the accessibility passes like any other.

### Reasoning check

You have two days before a review with Fernhill's owner. You must settle whether rescheduling should live in the reminder text message flow or inside a patient account. Predict the right fidelity and what you would show.

Sketches or wireframes of both flows, end to end, with the step count for each and the failure branches. The question is structural: which path a patient takes and how many steps it has. A polished mockup of one screen would answer a question nobody asked and invite comments on color. Two flows on one page, with real text, let the owner compare the thing that is being decided.

## Critique

A **design critique** is a meeting in which people assess a design against its goals in order to improve it. It is not a presentation, an approval gate, or a round of opinions. The difference lies in what the feedback is measured against.

### Asking for critique

The presenter sets up the session in under two minutes:

1. **The goal.** Read the problem statement from the brief. Feedback is judged against this.
2. **The person and situation.** A returning patient on a phone, in a work break.
3. **The stage.** "These are three rough structures; I want to pick one," or "This is nearly final; I am looking for anything broken."
4. **What you want feedback on, and what you do not.** "Flow and wording. Not color: it is not designed yet."

Then show the work and stop talking. A design that needs its designer to explain it has failed its first test, because the designer will not be present when a patient uses it.

### Giving critique

Useful feedback has three parts: what you observed, what it does to the person, and which goal that affects.

| Unhelpful | Useful |
|---|---|
| I do not like the calendar. | The calendar shows 30 days, and most have no free times. A patient in a work break has to tap several days to find one, which works against "book within a break". |
| Make the button bigger. | I did not see "Continue" until I scrolled. On a small phone it is below the fold after a day with many slots. |
| Can we try it in blue? | Is there a reason for teal? I ask because the confirmed status is also teal, and I read the button as a status. |

The first column proposes solutions or reports taste. The second reports a problem and leaves the solution to the designer, who knows the constraints. A reviewer may suggest a solution, but as a second step, after the problem is agreed.

Questions are a strong form of critique. "What happens when there are no slots this week?" either reveals a missing state or lets the designer show that it was handled.

### Receiving critique

Write everything down and do not defend. A defense tells reviewers to stop offering feedback. Ask "what made you expect that?" when a comment surprises you; the answer is often a mental-model mismatch worth more than the comment. After the session, sort the notes into three lists: will change, will not change with the reason, and needs evidence. Send that list to the people who attended. Nothing teaches a team to give good critique faster than seeing what happened to it.

Not all feedback is equal. Weigh it by how directly it bears on the goal and by what evidence supports it, not by the seniority of the person who gave it.

## Deciding, and writing it down

Convergence needs a decision, and a decision that lives only in memory gets reopened at every meeting. Record it in a few lines:

```markdown
## Decision: slot selection is a list of next free times, not a month calendar
Date: <date>   Decided by: <who>

Options considered:
1. Month calendar. Familiar, but most days are empty and it takes several taps to find a time.
2. List of next free times. One screen, no searching, weak for patients who need a specific date.
3. Ask a preference, then suggest three times. Fewest taps, hides choice.

Chosen: 2, with a "pick a date" link for the specific-date case.
Because: the job is "secure a time in a work break"; option 2 has the shortest path to it.
We will know it was wrong if: more than 20% of patients use "pick a date", or completion is under 70%.
```

The last line is the one that makes it a design decision instead of a preference. It names the evidence that would reverse it, so that reversing it later is an ordinary event and not a defeat.

The format mirrors the architecture decision record that engineering teams use; see [Documentation](../../software-engineering/12-documentation/README.md) in *Software Engineering*.

## Handoff

A **handoff** transfers a design to the person who will build it. The usual failure is that the designer hands over the ideal state as a picture, and the engineer has to rediscover or invent everything else. The test is the one from [Escalation and Handoff](../../field-engineering/07-escalation-and-handoff/README.md) in *Field Engineering*: a handoff is accepted when the receiver can act without calling you.

A handoff specification has eight parts.

```markdown
# Handoff: <feature>

## Goal and measure
<Problem statement. Link to the brief.>

## Flow
<The flow diagram, with failure branches.>

## Screens and states
<The state matrix. One design or a sentence per cell.>

## Behavior
<What each control does. Validation rules and timing. Loading thresholds.
What is optimistic and what waits for the server.>

## Content
<Exact text for every label, button, empty state, and error.>

## Tokens and components
<Which existing components are used, with which variant. Any new component, and why.
Every value is a token; list any that is not.>

## Accessibility
<Element for each control, accessible names, focus order, focus management,
keyboard behavior, reduced-motion behavior.>

## Acceptance criteria
<A checklist that can be verified in the built product.>
```

**Acceptance criteria** are statements that are plainly true or false of the built feature. They are what closes the loop between the design and the code.

```markdown
- [ ] With no free times this week, the list shows "No times this week" and a button to the next week that has times.
- [ ] Tapping a time and then Continue sends one request, even if Continue is tapped twice.
- [ ] If the slot was taken, the patient stays on the list, sees "That time was just taken", and the taken time is gone.
- [ ] The whole flow can be completed with a keyboard, and focus is always visible.
- [ ] At 200% zoom and 320 px width there is no horizontal scrolling.
```

Three practices make handoff work beyond the document. Involve the engineer before the design is final; they know which states are expensive and which data does not exist. Stay available while it is built, because questions will come. And review the built result in the browser against the acceptance criteria, at phone and desktop widths, before calling it done. A design is finished when the shipped product matches it, not when the file is delivered.

The design system reduces how much a handoff has to say. If "primary button, loading state" is already a tested component, the specification names it and moves on. That is the subject of the next four chapters.

## Where this leads

[Design Systems](../08-design-systems/README.md) and [Storybook](../09-storybook/README.md) turn the "tokens and components" and "screens and states" sections into shared, tested code. [Testing Designs](../10-testing-designs/README.md) covers the usability tests that settle which option wins. In an interview loop, critique is tested directly in the app critique stage, and decision records are the raw material of a case study ([Portfolio and Interviews](../12-portfolio-and-interviews/README.md)).

### Further reading

- Design Council, [The Double Diamond](https://www.designcouncil.org.uk/our-resources/the-double-diamond/) (free).
- Adam Connor and Aaron Irizarry, [*Discussing Design*](https://www.oreilly.com/library/view/discussing-design/9781491902394/) (commercial book).
- Dust, [Field study: prototypes over mockups](https://dust.tt/blog/field-study-prototypes-over-mockups) (free).
- Julie Zhuo, [How to do a product critique](https://medium.com/the-year-of-the-looking-glass/how-to-do-a-product-critique-98b657050638) (free).

## Exercise

**Scenario.** Take Fernhill's rescheduling from options to a handoff.

Add three documents to the design file:

1. **`options.md`**: three structurally different sketches for rescheduling, each with its step count and one sentence on what it is best and worst at.
2. **`decision.md`**: a critique of the three, run with at least one other person using the setup above, followed by a decision record in the format shown. If you work alone, write the critique yourself a day after sketching, against the brief.
3. **`handoff.md`**: the eight-part handoff for the chosen option, reusing your flow, state matrix, copy, tokens, and accessibility review from earlier chapters.

### Done when

- The three options differ in structure, not in styling.
- The decision record names the evidence that would reverse it.
- The handoff has at least eight acceptance criteria, each one verifiable in a browser, with at least two covering failure states and two covering accessibility.
- A person who has not seen the design can read the handoff and describe what happens when a slot is taken.

## Key terms

- **Diverge / converge**: to diverge is to generate options without judging them; to converge is to judge them against a criterion and choose one.
- **Double Diamond**: the Design Council's model of design as two rounds of widening and narrowing, the first for the problem and the second for the solution.
- **Fidelity**: how closely a sketch, wireframe, mockup, or prototype resembles the finished product in appearance and behavior.
- **Wireframe**: a low-fidelity layout of a screen made of boxes and real text, used to settle content and order before visual design.
- **Prototype**: a version of a design that can be operated, built to answer a question about behavior or flow before the product is built.
- **Design critique**: a session in which people assess a design against its stated goals in order to improve it, reporting problems and their effects.
- **Decision record**: a short written record of a decision, the options considered, the reason for the choice, and the evidence that would reverse it.
- **Handoff**: the transfer of a design to the person who builds it, complete when that person can build it without asking the designer.
- **Acceptance criteria**: statements that are plainly true or false of a built feature, used to check that the product matches the design.

## Summary

- A process exists to learn cheaply. Widen to several options, narrow with a criterion, then spend effort on detail.
- Pick the lowest fidelity that answers the current question, with real text and real data.
- Critique measures a design against its goal. Report the problem and its effect; let the designer choose the fix.
- Record each decision with its options, its reason, and the evidence that would reverse it.
- Hand off flow, states, behavior, content, tokens, accessibility, and acceptance criteria, and review the built result.

## Review questions

1. A designer presents one polished mockup and asks for feedback. The review produces comments about the shade of the button. What went wrong, and at which point in the process?
   <details><summary>Answer</summary>The design converged too early and was shown at too high a fidelity for the open question. With one option, nobody can judge whether the structure is right, and a polished picture invites comments on polish. The designer should have brought several low-fidelity structures and stated that the question was which structure to pursue.</details>
2. You need to know whether patients notice the "pick a date" link. Which fidelity do you need, and why not a lower one?
   <details><summary>Answer</summary>A clickable prototype with realistic visual design, tested with a few people. Noticing depends on visual hierarchy, so a sketch or a wireframe would not predict it: the link's size, position, and contrast in the real layout are what is being tested.</details>
3. Rewrite the critique "This screen is too busy" in the three-part form.
   <details><summary>Answer</summary>For example: "The screen shows the practitioner's photo, a biography, a map, and the times. I had to scroll to reach the times, and a patient in a work break came here to choose one. That works against the goal of booking within a break." It states the observation, the effect on the person, and the goal affected.</details>
4. Why should a decision record name the evidence that would reverse the decision?
   <details><summary>Answer</summary>It turns a preference into a testable claim. The team agrees in advance what result would mean the choice was wrong, so reversing it later is a planned response to evidence instead of a reopened argument. It also tells the team what to measure after launch.</details>
5. Which of these is an acceptance criterion, and what is wrong with the other? (a) "The booking flow should feel fast and intuitive." (b) "After Continue is tapped, the button shows a Booking state within 100 ms and ignores further taps."
   <details><summary>Answer</summary>(b) is an acceptance criterion: it is plainly true or false of the built product and can be checked. (a) cannot be verified, because "fast" and "intuitive" have no threshold and no test. To make it usable, replace it with measurable statements such as a response threshold and a task success rate from a usability test.</details>
