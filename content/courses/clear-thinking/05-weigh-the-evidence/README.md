# Weigh the Evidence

Evidence is something you would be more likely to see if a claim were true than if it were false. This chapter shows how to judge how much a piece of evidence should move you.

> **Learning objectives**
> - Use counts of people to work out what a positive test means.
> - Judge a witness by closeness, delay, and interest.
> - Count independent sources in place of counting voices.

## Start with how common it is

A disease affects 1 in 100 people. A test finds 90 percent of the people who have it. It also gives a false alarm to 9 percent of the people who do not. Your test is positive. How likely is it that you have the disease?

Write down a guess before you read on.

Now imagine 1,000 people:

| Group | People | Test positive |
|---|---:|---:|
| Have the disease | 10 | 9 |
| Do not have it | 990 | about 89 |
| Total | 1,000 | about 98 |

Of about 98 positive tests, 9 are real. The chance is about **9 percent**, not 90. The test is good. The disease is rare, so most of the alarms come from the large healthy group.

Change one number and look again. In a clinic where 20 in 100 patients have the disease, 1,000 patients give 180 real positives and 72 false alarms. The chance is now 180 out of 252, about **71 percent**. The same test gives the same result and means something very different.

This is why a surprising claim needs more evidence than an ordinary one. You start from how common such things are, and then you update. *Mathematics* gives the general formula, Bayes' rule, in a [worked problem set](../../mathematics/13-probability-statistics/09-problem-set-a.md).

## Ask what you would see if it were false

A clue is useful only when it separates two explanations. Your friend is late. "She forgot me" fits. "The train stopped" fits too. Her being late tells you almost nothing about which one is true. A message from the train company does.

For each piece of evidence, ask two questions:

1. How likely is this if the claim is true?
2. How likely is this if the claim is false?

If the two answers are close, the evidence is weak, however dramatic it feels.

## Weigh a witness

Most of what you know came from other people. Ask four things about each of them:

| Question | Stronger | Weaker |
|---|---|---|
| Were they there? | They saw it. | They heard about it. |
| How soon did they record it? | The same day | Years later |
| What do they gain if you believe them? | Nothing, or it costs them. | Money, safety, or blame for a rival |
| Do they know this subject? | It is their field. | They are known for something else. |

A person who admits something that hurts their own side deserves extra attention. People seldom invent embarrassing facts about themselves. A gain is a reason to check, and it is not proof of a lie. An interested person can tell the truth.

## Ten voices can be one source

Ten newspapers print the same quotation. If all of them copied one agency report, you have one source with ten copies. If that report is wrong, all ten are wrong together.

Follow each voice back until it stops:

```mermaid
flowchart BT
  A[Blog] --> C[Newspaper]
  B[Television report] --> C
  C --> D[One unnamed official]
  E[Court record] --> F[Sworn testimony]
```

There are three modern voices here, and two independent sources. Agreement is strong when it comes from people who could not have copied each other, and strongest when they disagree about everything else.

## Reasoning check

A security system flags 5 percent of honest travelers and 95 percent of smugglers. One traveler in 1,000 is a smuggler. The system flags a traveler. Two officers then say, "The system flagged this person, so it is almost certainly a smuggler." How likely is it, and how much do two officers add?

<details><summary>Worked answer</summary>

Imagine 100,000 travelers. About 100 are smugglers, and 95 of them are flagged. Of the 99,900 honest travelers, 5 percent, about 4,995, are flagged too. That gives 95 smugglers among 5,090 flags, or about 2 percent.

The officers add nothing. Both rest on the same flag, so they are one source. A search of the bag would be an independent check.

The flag still did useful work. It raised the chance from 0.1 percent to about 2 percent, so the search is worth doing. It is a reason to look, not a reason to conclude.

</details>

## Key terms

- **Base rate**: how common something is before you look at the evidence for one case. Ignoring it makes rare events look far more likely than they are.
- **Independent sources**: sources that did not get their information from each other or from the same place. Only independent agreement adds strength.
- **Statement against interest**: a statement that harms the speaker or the speaker's own side. It is less likely to be invented, so it usually deserves more weight.

## Summary

- Start from the base rate, then update.
- Evidence counts when it would look different if the claim were false.
- Judge a witness by closeness, delay, interest, and field.
- Count sources, not voices.

## Review questions

1. A test that is right 99 percent of the time says that you have a very rare condition. Should you panic?

   <details><summary>Answer</summary>

   Not yet. If the condition affects 1 person in 10,000, a test with 1 percent false alarms flags about 100 healthy people for each sick one. Ask how common the condition is for people like you, and take a second test of a different kind.

   </details>

2. A politician says that a rival's plan will fail. What do you check?

   <details><summary>Answer</summary>

   The politician gains if you believe it, so the statement alone is weak. That does not make it false. Look for the reasons given and check them with a source that does not gain, or with one from the rival's own side that admits a problem.

   </details>
