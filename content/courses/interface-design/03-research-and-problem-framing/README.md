# Research and Problem Framing

Most failed designs are good answers to the wrong question. The team built the feature the stakeholder described, the screens were clear, and nobody used them, because the obstacle the customer actually faced was somewhere else. Research is the work of finding out where. It is cheap compared with building, and its product is a decision: which problem to solve, for whom, and how you will know.

This chapter is about the smallest amount of research that changes a decision. You will learn to turn assumptions into questions, to interview without leading, to watch a task instead of asking about it, and to write what you learned as a brief that a design can be judged against. It does not teach academic research method. A product team needs enough rigor to avoid fooling itself, and no more.

> **Learning objectives**
> - Sort assumptions by risk and choose the research method that tests the riskiest one.
> - Run an interview that collects past behavior instead of opinions and predictions.
> - Describe a task as a job, a sequence of steps, and the points where it breaks.
> - Write a design brief with a problem statement, a measure, constraints, and what is out of scope.

## Before you begin

You should have the `brief.md` from [The Work and the Bar](../01-the-work-and-the-bar/README.md#exercise), including its list of assumptions. The primary reference is [*Just Enough Research*](https://abookapart.com/products/just-enough-research) by Erika Hall. A supplement is [*The Mom Test*](https://www.momtestbook.com/) by Rob Fitzpatrick, a short book on asking questions that people cannot answer politely and falsely.

## Start from assumptions

Every brief rests on claims nobody has checked. Fernhill's owner believes patients want to book online. You wrote that returning patients know their practitioner's name. Both may be true. The first step of research is to list such claims and decide which ones deserve the effort of checking.

Rank each assumption on two questions: how bad is it if this is wrong, and how sure are we?

| Assumption | If wrong | Evidence today | Priority |
|---|---|---|---|
| Patients would book online if they could | The whole project fails | 8% use the web form, which is poor | Test first |
| No-shows are caused by forgetting | The reminder feature does nothing | None | Test first |
| Patients know their practitioner's name | One screen needs a different default | None | Test cheaply |
| Patients prefer morning slots | Slot ordering is slightly worse | Receptionist's impression | Skip for now |

The assumptions that are both damaging and unsupported are the **riskiest assumptions**. Research them first. The last row shows the other half of the skill: some things are not worth knowing yet, because no answer would change what you build next.

## Choose the method by the question

Research methods differ on two axes. Some record what people **say** and some what people **do**. Some explain **why** (qualitative, a few people in depth) and some measure **how many** (quantitative, many people in little depth).

| Question | Method | What it gives | What it cannot give |
|---|---|---|---|
| Why do people do this? What is the obstacle? | Interview | Reasons, vocabulary, the story of a real attempt | How common the behavior is |
| What do people actually do? | Observation; usability test | Steps, workarounds, errors people do not mention | Why, unless you ask afterwards |
| How many do it, how often? | Analytics; records; survey | Size and frequency | Reasons |
| Which of two designs performs better? | Experiment (A/B test) | A measured difference | Why it differs |

![Research methods on two axes: interviews ask why from what people say, observation and usability tests ask why from what people do, surveys count what people say, and analytics, records and A/B tests count what people do.](figures/methods-map.svg)

The most common error is using a say method for a do question. People are poor reporters of their own behavior and worse predictors of it. "Would you use online booking?" collects a polite yes. The appointment book, which records who booked how, cannot be polite.

For Fernhill the riskiest assumptions are why questions about a small population, so interviews come first, backed by the one quantitative source the clinic already has: its appointment records. Usability tests and experiments come after there is something to test ([Testing Designs](../10-testing-designs/README.md)).

## Interviews that collect facts

An interview is useful to the extent that it collects facts about the past. Three rules do most of the work.

**Ask about a specific past event.** "Tell me about the last time you booked an appointment here" produces a story with a time, a place, a device, and a problem in it. "How do you usually book?" produces a tidy generalization that leaves out the awkward parts.

**Do not ask about the future or about your idea.** "Would you use an app for this?" and "Do you like this design?" ask the person to predict or to be kind. Neither answer is evidence.

**Ask what happened next, and then stay quiet.** The detail that reshapes a design usually arrives in the pause after an answer.

| Instead of | Ask |
|---|---|
| Would you book online if you could? | Tell me about the last time you needed to book. What did you do first? |
| Is the phone line a problem? | When did you make the call? What happened when you did? |
| Why do people miss appointments? | Have you missed one in the last year? Walk me through that day. |
| Do you find our reminder texts helpful? | Do you remember getting a message before your last visit? What did you do with it? |

### A worked excerpt

Here is a short stretch of an interview with a Fernhill patient, with the interviewer's reasoning.

> **Interviewer:** Tell me about the last time you booked an appointment.
>
> **Patient:** Three weeks ago. I rang on my lunch break, but it was engaged, so I tried again at about five and nobody picked up.
>
> **Interviewer:** What did you do then?
>
> **Patient:** Left it. Rang the next morning from the car park at work.
>
> **Interviewer:** So about a day went by. Was that a problem?
>
> **Patient:** My back was bad, so yes. I nearly went to the walk-in place instead.

Three facts came out that no survey question would have asked for. The patient tries to book in breaks from work, which are also the clinic's busiest phone hours. A failed attempt costs a day. And the clinic is losing patients to a competitor at the moment of booking, which the owner's request did not mention at all.

The interviewer's third question, "Was that a problem?", is the weakest of the three. It suggests the answer. "What was that day like?" would have been safer. Notice the flaw even in a good interview; you will make the same one.

### How many interviews

For a narrow question in a fairly uniform group, five to eight interviews usually surface the main patterns: you start hearing the same stories again. That is a rule of practice, not a statistical guarantee, and it applies per group. Fernhill has at least three groups with different tasks: returning patients, new patients, and the receptionist. Five returning patients tell you nothing about the receptionist.

Interviews tell you what exists, not how common it is. "Three of six patients mentioned the engaged line" means the problem is real and worth sizing. It does not mean half of all patients have it. To size it, go to a count: the phone system's log of unanswered calls.

## From notes to a task

Raw notes are not yet usable. Two short analyses turn them into something a design can answer.

### The job

A **job to be done** states what the person is trying to achieve, independent of any product:

```markdown
When <situation>, I want to <motivation>, so I can <outcome>.
```

For the patient above: "When my back flares up during a work day, I want to secure a time with my physiotherapist in the next break I get, so I can stop worrying about it and get treated this week."

The statement contains no product, which is its purpose. It shows that the competitor is the walk-in clinic and the engaged tone, and it shows the real deadline, which is the length of a work break.

### The steps and where they break

A **task analysis** lists what the person does today, step by step, and marks where each step fails.

| Step | Today | Where it breaks |
|---|---|---|
| 1. Decide to book | Pain flares; remembers at work | None |
| 2. Find a moment | Lunch break | Clinic's phone is busiest at lunch |
| 3. Reach the clinic | Phone call | Engaged, or unanswered after 5 pm |
| 4. Agree a time | Receptionist reads out slots | Must hold several options in mind while checking a calendar |
| 5. Record it | Writes it down, or does not | No record; relies on memory |
| 6. Attend | Two weeks later | Forgot; or a clash appeared and rescheduling needs another call |

Each break is a candidate problem, and now they can be compared. Step 3 loses bookings. Step 4 is a working-memory problem of the kind described in [How People See and Decide](../02-how-people-see-and-decide/README.md#memory-show-do-not-ask-people-to-remember). Steps 5 and 6 are where no-shows come from, and the table suggests two separate causes, forgetting and the cost of rescheduling. Those need different designs, and only evidence can tell you how many no-shows each one explains.

### Reasoning check

The owner assumed no-shows are caused by forgetting. Suppose your interviews find that four of six patients who missed an appointment knew about it and could not attend. Predict how the plan changes.

A reminder solves forgetting and does nothing for a patient who already knows they cannot come. The stronger design is a reminder that contains a one-tap way to reschedule or cancel, so the slot returns to the schedule and someone else can take it. The measure changes too. "Reminders sent" was never an outcome, and now even "no-show rate" needs a partner: the share of cancelled slots that get rebooked. The check that would support this plan is a count from the appointment records of how many missed slots stayed empty.

## The design brief

Research ends in a short document that the design will be judged against. Write it before designing, and get the stakeholder to agree to it. A **design brief** has six parts.

```markdown
# Brief: <name>

## Problem
<Problem statement with baseline, target, time, and guardrail.>

## Who
<The person, their situation, device, and job to be done.>

## Evidence
<What we observed, from how many people, and what we counted. Mark guesses as guesses.>

## Constraints
<Time, technology, legal, brand, and people. What cannot change.>

## Out of scope
<What we decided not to solve now, and why.>

## Open questions
<What we still do not know, and how we will find out.>
```

Two parts are routinely left out, and they are the two that prevent the most waste. **Out of scope** is where the product judgment shows. Fernhill's first release might exclude payments, new-patient intake forms, and practitioner biographies. Writing that down converts later arguments ("but what about payments?") into a decision that was already made. **Open questions** keeps the brief honest: it separates what you observed from what you still assume.

### Choosing a measure

A measure should move when the person's problem is solved, and should be hard to move any other way. Three kinds are useful at the level of a task:

- **Task success rate**: the share of attempts that end in the goal.
- **Time on task**: how long a successful attempt takes.
- **Error rate**: how often people take a wrong step, including steps they recover from.

For a product over time, Google's [HEART framework](https://research.google/pubs/measuring-the-user-experience-on-a-large-scale-user-centered-metrics-for-web-applications/) names five categories to choose from: happiness, engagement, adoption, retention, and task success. Pick the one or two that match the problem. Fernhill's are adoption (share of bookings made online) and task success (share of started bookings completed).

Be careful with measures that are easy to raise without helping anyone. Time spent in a booking flow going up is bad. Page views, taps, and "engagement" in a tool people use because they are in pain are not evidence of value.

## Where this leads

The brief is the input to every design chapter. The job statement decides the hierarchy in [Layout, Type, and Color](../04-layout-type-and-color/README.md). The task table becomes the flow in [States, Flows, and Words](../05-states-flows-and-words/README.md). The measures return in [Testing Designs](../10-testing-designs/README.md), where you check them. In an interview loop, this chapter is what a "product thinking" or whiteboard exercise tests ([Portfolio and Interviews](../12-portfolio-and-interviews/README.md)).

Field engineers run the same kind of conversation with a customer's technical team; compare [Discovery](../../field-engineering/01-discovery/README.md) in *Field Engineering*.

### Further reading

- Erika Hall, [*Just Enough Research*](https://abookapart.com/products/just-enough-research), second edition (commercial book).
- Rob Fitzpatrick, [*The Mom Test*](https://www.momtestbook.com/) (commercial book).
- Kerry Rodden, Hilary Hutchinson, and Xin Fu, [Measuring the User Experience on a Large Scale](https://research.google/pubs/measuring-the-user-experience-on-a-large-scale-user-centered-metrics-for-web-applications/), 2010 (free).

## Exercise

**Scenario.** You cannot interview Fernhill's patients, because they do not exist. Interview real people about a real equivalent instead: the last time they booked a medical, dental, or similar appointment.

Add three documents to the design file:

1. **`research-plan.md`**: your assumptions from Chapter 1, ranked as in the table above, with a method chosen for the top three.
2. **`interviews.md`**: an interview guide of six to eight questions, then notes from at least three interviews of about fifteen minutes each. Record what people did, in their words.
3. **`design-brief.md`**: the six-part brief for Fernhill's booking and rescheduling, using what you learned. Mark anything carried over from the fictional brief as given, and anything from your interviews as observed.

### Done when

- No question in the guide asks about the future or about a design.
- The notes contain at least one fact that contradicts or sharpens an assumption from Chapter 1, and the brief says how the plan changed.
- The brief has a job statement, a measure with a guardrail, and at least three items that are out of scope.

## Key terms

- **Riskiest assumption**: an unchecked claim that would do the most damage to a project if false; the one to research first.
- **Qualitative research**: research with a few people in depth that explains why something happens, such as interviews and observation.
- **Quantitative research**: research that counts how many or how often across many people, such as analytics, records, and surveys.
- **Job to be done**: a statement of what a person is trying to achieve in a situation, written without reference to any product.
- **Task analysis**: a step-by-step account of how a person does something today, marking where each step fails.
- **Design brief**: a short document written before design that states the problem, the person, the evidence, the constraints, what is out of scope, and the open questions.
- **Task success rate**: the share of attempts at a task that end with the person reaching the goal.
- **HEART framework**: a set of five categories of user-centered measures: happiness, engagement, adoption, retention, and task success.

## Summary

- List assumptions, rank them by damage and by how little evidence supports them, and research the riskiest first.
- Match the method to the question: interviews for why, observation for what people do, counts for how many, experiments for which is better.
- Ask about specific past events. Do not ask people to predict their behavior or to judge your idea.
- Turn notes into a job statement and a task table that shows where the steps break.
- Write a brief with a measure, a guardrail, and an explicit list of what is out of scope before designing.

## Review questions

1. A survey reports that 87% of patients "would like online booking." Why is this weak evidence, and what would be stronger?
   <details><summary>Answer</summary>It asks people to predict their own behavior and costs them nothing to agree with. Stronger evidence is behavior: how many unanswered calls the phone log shows, how many patients abandoned the existing web form, or how many take up a simple trial such as a rebooking link sent by text message.</details>
2. Rewrite the question "Do you find it hard to reach us by phone?" so that it collects a fact.
   <details><summary>Answer</summary>"Tell me about the last time you called us. When was it, and what happened?" The original leads the person toward agreeing and asks for a general opinion. The rewrite asks for one specific past event and lets the difficulty appear, or not, in the story.</details>
3. Four of six interviewed patients mention the engaged phone line. What can you conclude, and what can you not?
   <details><summary>Answer</summary>You can conclude that the problem exists, how it plays out, and that it is worth measuring. You cannot conclude that two thirds of all patients experience it; six people chosen for convenience do not estimate a proportion. Size it with a count, such as unanswered and engaged calls in the phone log per week.</details>
4. Why does a job statement leave the product out?
   <details><summary>Answer</summary>Because the person's goal exists without the product, and naming the product hides the real alternatives. "Secure a time in my next work break" reveals that the competition is the walk-in clinic and the engaged tone, and that the deadline is the length of a break. "Use the booking app" reveals nothing.</details>
5. A team picks "average time spent in the booking flow" as its success measure and wants it to rise. What is wrong?
   <details><summary>Answer</summary>For a task the person wants finished, more time is worse. The measure moves in the good direction when the design gets more confusing. Use task success rate and time on task for completed bookings, with time expected to fall, and keep the no-show rate as a guardrail.</details>
