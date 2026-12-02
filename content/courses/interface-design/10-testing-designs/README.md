# Testing Designs

A design is a prediction: if we build this, a patient in a work break will book a time. Until someone has tried, the prediction is untested, however confident the designer feels and however good the screen looks. Testing a design means finding the cheapest observation that could show the prediction is wrong, and making it before the mistake becomes expensive.

Three different questions hide inside "does the design work?". Can people use it? Is what we built the same as what we designed, and does it stay that way? Did it change the outcome it was meant to change? Each needs its own method, and a team that answers only one of them will be surprised by the other two. This chapter covers all three and ends with how to combine them.

> **Learning objectives**
> - Plan, run, and report a usability test, and state what five participants can and cannot tell you.
> - Run a heuristic evaluation and rate each finding by severity.
> - Protect a built interface with interaction, accessibility, and visual regression tests, and say what each one sees.
> - Size a simple experiment and read its result against a guardrail.

## Before you begin

You should have a prototype or built flow, the problem statement from [The Work and the Bar](../01-the-work-and-the-bar/README.md#a-problem-statement-a-design-can-fail), and the stories from [Storybook](../09-storybook/README.md). The experiment section uses the ideas in [Hypothesis tests](../../mathematics/13-probability-statistics/06-hypothesis-tests.md) in *Mathematics*. The primary reference is [*Rocket Surgery Made Easy*](https://sensible.com/rocket-surgery-made-easy/) by Steve Krug (commercial book), a complete guide to running your own usability tests.

## Three questions

| Question | Method | When | Evidence it gives |
|---|---|---|---|
| **Can people use it?** | Usability test; heuristic evaluation | Before building, on a prototype, and again after | Observed behavior of a few people; expert review against principles |
| **Does the product match the design, and stay matched?** | Interaction, accessibility, and visual regression tests | Continuously, on every change | A pass or a fail per state |
| **Did it change the outcome?** | Analytics; experiment (A/B test) | After release | A measured difference in the brief's measure |

The first is about people, the second about code, the third about results. None substitutes for another. An interface can pass every automated test and still be unusable. A usable design can be built wrongly. A usable, correct interface can still fail to move the measure, because the problem lay elsewhere.

## Usability testing

A **usability test** is a session in which a person tries to complete realistic tasks with a design while you watch. It is the highest-value method in this book for its cost, because it replaces argument with observation. The first time you watch a real person fail to find a button you thought was obvious, your design process changes.

### Planning

A test needs four things.

**Participants who resemble the real users.** For Fernhill, that means people over 45 who have booked a medical appointment recently, tested on their own phones. Colleagues are a poor substitute: they know software conventions and want you to succeed.

**Tasks written as goals, not instructions.** A **task scenario** gives a situation and a goal and leaves out the words on the screen.

| Weak | Better |
|---|---|
| Tap "Reschedule" and choose a new time. | You have an appointment on Thursday morning, and your manager has just called a meeting at that time. Do what you would do. |
| Find the cancellation policy. | You might need to cancel. You want to know if it will cost you anything. |

The weak tasks hand over the label to look for, and so test whether people can read. The better ones test whether the design makes the path findable.

**A measure for each task.** Record whether the person completed it without help (**task success**), how long it took, and where they went wrong.

**A script**, so that every session runs the same way and you do not lead.

### Running a session

1. **Set up.** "We are testing the design, not you. Nothing you do is wrong. I did not design this, so you will not hurt my feelings." The last sentence helps even when it is untrue of you; have a colleague run the session if you can.
2. **Ask them to think aloud.** "Say what you are looking at, what you are trying to do, and what you expect to happen." The **think-aloud protocol** exposes the mental model while it is at work.
3. **Give one task at a time and then stay silent.** This is the hard part. When the person struggles, do not help. The struggle is the data. If they ask "should I tap this?", reply "what would you do if I were not here?"
4. **Probe after the task, not during it.** "You paused on that screen. What were you thinking?"
5. **Record the screen and voice**, with consent, and take notes on what they did, not on your interpretation.

What a person does outranks what they say. Participants who failed a task routinely describe the design as "easy" afterwards. Count the behavior.

### How many people

Jakob Nielsen and Thomas Landauer modeled the share of usability problems found by $n$ participants as

$$
\text{found} = 1 - (1 - L)^n
$$

where $L$ is the proportion of problems that a single participant reveals. Across the projects they studied, $L$ averaged 0.31.

| Participants | Share of problems found, with $L = 0.31$ |
|---|---|
| 1 | $1 - 0.69^1 = 31\%$ |
| 3 | $1 - 0.69^3 = 67\%$ |
| 5 | $1 - 0.69^5 = 84\%$ |
| 8 | $1 - 0.69^8 = 95\%$ |

![With L = 0.31, 1, 3, 5 and 8 participants find 31%, 67%, 84% and 95% of problems; with L = 0.1, five participants find 41%.](figures/problems-found.svg)

This is the source of the advice to test with five people. The curve flattens: the sixth participant mostly shows you problems you have already seen. The more useful reading is about rounds. Fifteen participants in one round find nearly everything in a design you will then change. Three rounds of five, with fixes between, test three designs.

Check the assumption before you rely on the number. $L = 0.31$ is an average. If each person reveals only a tenth of the problems, as can happen in a large or varied product, then $L = 0.1$ and five participants find $1 - 0.9^5 = 41\%$. The model also assumes one kind of user. Fernhill's patients and its receptionist do different tasks and need separate rounds. And five participants support statements about what problems exist. They do not support percentages: "four of five failed" is a reason to fix the problem, not an estimate that 80% of all patients would fail.

### Reporting

A finding is an observation, its effect, and its severity.

| Severity | Meaning | Example |
|---|---|---|
| **4. Blocker** | People cannot complete the task | Three of five could not find how to reschedule |
| **3. Major** | People complete it with significant difficulty or an error | Four of five chose a time, then missed the Continue button below the fold |
| **2. Minor** | A hesitation or annoyance | Two paused at "session", expecting "appointment" |
| **1. Cosmetic** | Noticed by nobody but you | Misaligned icon |

Report the top five findings, with a short clip of each if you recorded. Watching a patient fail for thirty seconds persuades a team more than any slide. Fix the blockers and the majors, then test again. Fixing a problem often reveals the one behind it.

For a single summary number you can also ask the ten-question **System Usability Scale** after the session. It yields a score from 0 to 100, and 68 is the commonly cited average across products. Use it to compare versions of the same design over time. With five people it is far too noisy to interpret on its own.

## Heuristic evaluation

A **heuristic evaluation** is a review in which evaluators inspect a design against a list of recognized usability principles. It needs no participants, so it is fast, and it suits the days before a usability test: find the obvious defects yourself and spend participants on the ones you could not predict.

The standard list is Jakob Nielsen's ten heuristics:

| Heuristic | Check |
|---|---|
| 1. Visibility of system status | Does the person always know what is happening? |
| 2. Match between the system and the real world | Does it use the person's words and conventions? |
| 3. User control and freedom | Can they undo, go back, and leave? |
| 4. Consistency and standards | Does the same thing look and behave the same everywhere? |
| 5. Error prevention | Does the design prevent the error before it explains it? |
| 6. Recognition rather than recall | Are options and information visible? |
| 7. Flexibility and efficiency of use | Are there faster paths for frequent users? |
| 8. Aesthetic and minimalist design | Has everything that is not needed been removed? |
| 9. Help users recognize, diagnose, and recover from errors | Do messages say what happened and what to do? |
| 10. Help and documentation | Is help available at the point of need? |

Each maps to an earlier chapter: 1 and 9 to states and feedback, 2 to mental models and words, 6 to memory, 8 to hierarchy. Walk through each screen of a flow, note every violation with its heuristic and a severity, and have two or three people do it separately before merging the lists, because each evaluator finds different problems.

An evaluation predicts problems; it does not observe them. Evaluators flag things that real users sail past and miss things that stop real users. Use it to clean a design before testing, not in place of testing.

## Testing the build

Once a design is in code, the question changes from "is it right?" to "is it still right?". Interfaces regress quietly. A change to a shared token or component alters screens that its author never opened. The defense is automated tests on every change, and for interfaces they come in layers. Each layer sees one kind of defect.

| Layer | Checks | Catches | Cannot see |
|---|---|---|---|
| **Type and lint checks** | Props, token usage, forbidden patterns | A wrong variant; a raw hex value | Anything rendered |
| **Interaction tests** on stories | Behavior of one component | Continue does not enable; a loading button fires twice | Appearance; whole flows |
| **Accessibility tests** on stories | Detectable WCAG defects in each state | Missing names; low contrast in the error state | Focus order; whether a name is accurate |
| **Visual regression tests** | Pixels of each story against a baseline | Spacing, color, type, and layout changes | Behavior; whether the baseline was right |
| **End-to-end tests** | A whole flow in a real browser against the running application | The booking flow breaks between screens | Most individual states; they are slow, so there are few |

The first three were covered in [Storybook](../09-storybook/README.md#stories-as-tests). Two deserve more detail here.

### Visual regression tests

A **visual regression test** renders each story, takes a screenshot, and compares it with a stored baseline image. Any difference fails the check and is shown to a person as a before-and-after pair. That person either accepts it, which makes the new image the baseline, or rejects it as a bug.

It is the only automated check that sees what a person sees, and its coverage is exactly your stories: every cell of the state matrix, in each theme and at each width you configured. A one-line token change that tightens line height shows up as a few hundred changed screenshots, which is the correct size for that review.

Its weaknesses are practical.

- **Flakiness.** Animations, the current date, random data, and font loading make images differ between runs. Stories used for visual tests must be deterministic: fixed data, a fixed clock, animations disabled, fonts loaded before capture.
- **Reviewer fatigue.** If every change produces hundreds of differences, people start accepting them unread. Keep the story set meaningful and the baselines stable.
- **It checks sameness, not correctness.** An ugly baseline passes forever. The first approval of each story is a design review, and should be treated as one.

### End-to-end tests

An **end-to-end test** drives the real application in a browser through a whole task: open the reminder link, choose a new time, confirm, see the confirmation. Tools such as Playwright do this. Write a small number, for the flows the business depends on, and use role-based queries as in story tests. They are slow and break for more reasons than component tests, so they belong at the top of the stack, with few of them. The same reasoning as the test pyramid in [Testing](../../software-engineering/03-testing/README.md) applies.

### Reasoning check

A developer changes `space.inset.card` from 16 pixels to 12 pixels to make one dense screen fit. All interaction and accessibility tests pass. Predict what a visual regression run reports, and what the right response is.

It reports a difference on every story that contains a card, across the whole product, which may be hundreds of images. The tests that passed could not see the change, because nothing behavioral or semantic changed. The right response is to reject it. The developer wanted a dense variant on one screen and changed a value shared by all. Either the card needs a `density` variant with its own token, or the screen needs a different layout. The visual test turned a silent, product-wide change into a visible decision.

## Did it change the outcome?

A shipped design has to be checked against the brief's measure. The simplest check is before and after: online bookings were 8% of the total and are now 34%. That is worth reporting, and it is weak evidence of cause, because other things changed in the same weeks: the season, a mail-out, a new practitioner.

An **A/B test** removes that doubt. Users are assigned at random to the current design (the control) or the new one (the variant), both run at the same time, and the difference in the measure is compared. Random assignment means that the two groups differ only in the design, on average.

### How many users

An experiment needs enough users to tell a real difference from chance. A widely used approximation, for a significance level of 5% and a power of 80%, gives the number needed in each group as

$$
n \approx \frac{16\, p\,(1 - p)}{\delta^2}
$$

where $p$ is the baseline rate and $\delta$ is the smallest difference worth detecting, both as proportions.

Suppose 40% of patients who start a booking finish it, and you care about an improvement of 5 percentage points or more. Then $p = 0.4$ and $\delta = 0.05$:

$$
n \approx \frac{16 \times 0.4 \times 0.6}{0.05^2} = \frac{3.84}{0.0025} = 1536
$$

About 1,500 started bookings in each group, 3,000 in total. Fernhill has about 180 appointments a week, so this experiment would take months, and a single clinic should not run it. That is a real and common conclusion. Small products cannot detect small effects. They learn from usability tests and from large before-and-after changes, and they save experiments for changes big enough to see. The formula also shows why: halving $\delta$ quadruples $n$.

![At a 40% baseline, detecting 5 points needs 1,536 users per group and detecting 2.5 points needs 6,144.](figures/ab-sample-size.svg)

### Reading a result

Four habits prevent most misreadings.

- **Decide the measure, the guardrail, and the sample size before starting**, and write them down. Choosing the measure after seeing the data finds a winner every time.
- **Do not stop early because the result looks good.** Checking daily and stopping at the first significant day inflates false positives.
- **Check the guardrail.** A variant that raises completed bookings and also raises no-shows has not won.
- **Report the size of the effect with its uncertainty**, not only whether it was significant. "Completion rose 6 points, plausibly between 2 and 10" supports a decision. "It was significant" does not.

An experiment tells you which version performed better. It does not tell you why, and it cannot tell you about a design you did not build. Pair it with usability tests, which explain the why.

## A test strategy

Put the methods on one timeline for a feature:

| Stage | Method | Cost | Stops |
|---|---|---|---|
| Options | Critique against the brief | An hour | The wrong structure |
| Prototype | Heuristic evaluation, then a usability test with five people | Two days | Unusable flows |
| Build | Interaction, accessibility, and visual tests on stories; a few end-to-end tests | Continuous | Defects and regressions |
| Before release | Keyboard and screen reader passes; a check at phone and desktop widths | Half a day | Barriers that automation misses |
| After release | The brief's measure and guardrail; an experiment if traffic allows | Weeks | Shipping something that did not help |

The ordering follows cost. Each method catches what it can at the cheapest moment, so that expensive methods are spent on what only they can find.

## Where this leads

[Consistency at Scale](../11-consistency-at-scale/README.md) wires these checks into a team's workflow so that they run without anyone remembering. In an interview, a candidate who can say how they tested a design, what the result was, and what they changed stands apart from one who shows only final screens ([Portfolio and Interviews](../12-portfolio-and-interviews/README.md)).

### Further reading

- Steve Krug, [*Rocket Surgery Made Easy*](https://sensible.com/rocket-surgery-made-easy/) (commercial book).
- Jakob Nielsen, [Why You Only Need to Test with 5 Users](https://www.nngroup.com/articles/why-you-only-need-to-test-with-5-users/) and [How to Conduct a Heuristic Evaluation](https://www.nngroup.com/articles/how-to-conduct-a-heuristic-evaluation/) (free).
- Ron Kohavi, Diane Tang, and Ya Xu, [*Trustworthy Online Controlled Experiments*](https://experimentguide.com/) (commercial book).
- Playwright, [documentation](https://playwright.dev/docs/intro) (free).

## Exercise

**Scenario.** Test your Fernhill rescheduling design with real people and protect it with automated checks.

Add to the design file:

1. **`test-plan.md`**: three task scenarios written as goals, the measure for each, a session script, and a description of who you will recruit.
2. **`usability-findings.md`**: results from at least three sessions on a clickable prototype or your coded components. For each task, record success, time, and what happened. List findings with severities, and the change you made for each blocker and major.
3. **`heuristics.md`**: a heuristic evaluation of the same flow, done before the sessions. Afterwards, mark which predicted problems appeared and which problems you did not predict.
4. **`experiment.md`**: a plan for an A/B test of one change: the measure, the guardrail, the baseline, the smallest difference worth detecting, the sample size with the arithmetic, and how long it would take at Fernhill's volume.

### Done when

- No task scenario contains a word that appears on the screen it tests.
- At least one finding came from behavior that contradicted what the participant said.
- The comparison of predicted and observed problems names at least one in each direction.
- The experiment plan states honestly whether the experiment is feasible at this volume.

## Key terms

- **Usability test**: a session in which a representative person attempts realistic tasks with a design while an observer records what they do.
- **Task scenario**: a situation and a goal given to a usability test participant, written without the words that appear in the interface.
- **Think-aloud protocol**: asking a participant to say what they are looking at, trying to do, and expecting as they work.
- **Heuristic evaluation**: an inspection of a design by evaluators against a list of recognized usability principles, producing predicted problems with severities.
- **System Usability Scale (SUS)**: a ten-question survey that gives a usability score from 0 to 100, used to compare versions of a design.
- **Visual regression test**: an automated test that compares a screenshot of each component state or page with an approved baseline and reports differences for a person to judge.
- **End-to-end test**: an automated test that drives the real application in a browser through a whole task.
- **A/B test**: an experiment that assigns users at random to the current design or a new one, runs both at once, and compares a chosen measure.

## Summary

- A design is a prediction. Test whether people can use it, whether the build matches it, and whether it changed the outcome.
- Usability tests need real users, goal-based tasks, and silence. Five participants per round find most problems of one user group; they do not give percentages.
- Heuristic evaluation finds predictable defects cheaply and does not replace watching people.
- Automated tests come in layers. Interaction tests see behavior, accessibility tests see detectable defects, visual tests see pixels, and end-to-end tests see flows.
- An experiment needs a measure, a guardrail, and a sample size fixed in advance. Small products often cannot run one.

## Review questions

1. Rewrite the usability task "Click Book Now and select a 30-minute follow-up appointment."
   <details><summary>Answer</summary>"Your physiotherapist asked you to come back in two weeks for a follow-up. Arrange that." The original gives the button label and the option name, so it tests reading. The rewrite gives a situation and a goal and leaves the participant to find the path, which is what the design is supposed to make easy.</details>
2. With $L = 0.2$, what share of problems do five participants find? What does that imply for planning?
   <details><summary>Answer</summary>1 − 0.8⁵ = 1 − 0.328 = 0.672, about 67%. When each participant reveals fewer problems, five participants find noticeably less than the often-quoted 84%. Plan more rounds, or more participants per round, for large or varied products, and never treat one round of five as complete coverage.</details>
3. A participant fails to reschedule, gives up, and then says "that was pretty straightforward." What do you record?
   <details><summary>Answer</summary>A task failure, with what they did and where they stopped. People are polite and often blame themselves, so their summary is unreliable. Behavior is the evidence. The remark can be noted, but the finding is a blocker.</details>
4. All story-based interaction and accessibility tests pass after a change, but users report that cards "look cramped." Which test was missing, and what does it need in order to be reliable?
   <details><summary>Answer</summary>A visual regression test, the only layer that sees pixels. To be reliable its stories must be deterministic: fixed data and clock, animations disabled, and fonts loaded before capture. Its first baseline also needs a real design review, because it only checks that later renders match.</details>
5. The baseline completion rate is 25% and the team wants to detect a 2-point improvement. Estimate the users needed in each group, and comment.
   <details><summary>Answer</summary>n ≈ 16 × 0.25 × 0.75 / 0.02² = 3 / 0.0004 = 7,500 in each group, 15,000 in total. Small effects need very large samples, because the sample size grows with the inverse square of the difference. A low-traffic product cannot run this experiment in a useful time and should rely on usability tests and on larger changes.</details>
