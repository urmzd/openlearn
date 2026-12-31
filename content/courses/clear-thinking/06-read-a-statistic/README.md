# Read a Statistic

A number can be correct and still mislead. Before you trust one, ask where it came from, what it leaves out, and what it is compared with.

This page covers the traps you will meet first. [Statistical biases](01-statistical-biases.md) adds seven more, from results that drift back to the average to numbers that people are paid to move.

> **Learning objectives**
> - Find out who was counted and who was missing.
> - Choose an average that describes a typical case.
> - Explain how a trend can reverse when you split the data.
> - Say why a link between two things does not show that one causes the other.

## Who is in the number?

A gym reports that 9 in 10 members reach their goal. Ask who answered. If the gym asked only people who still come after a year, the ones who quit are missing. The number describes the people who stayed.

Every statistic comes from a group that somebody chose. Ask:

1. Who was counted?
2. Who could not be counted, or did not answer?
3. Would the missing people change the result?

A large sample does not fix a skewed one. A million answers from the wrong group give a precise wrong number.

## Which average?

Seven people have these incomes, in thousands: 30, 32, 34, 36, 38, 40, and 350.

- The **mean** is the total divided by seven: $560 / 7 = 80$.
- The **median** is the middle value: 36.

"The average income here is 80,000" is true. Six of the seven people earn half of that or less. When a few values are very large, the median describes a typical person better. If a report says "average", find out which one.

## Compared with what?

"The risk doubled" can mean 1 in 10 became 2 in 10. It can also mean 1 in a million became 2 in a million. Ask for the actual counts before and after. A change in percent with no starting number is half of a statistic.

## When the total hides the truth

In 1986, doctors compared two treatments for kidney stones ([Charig and others](https://pmc.ncbi.nlm.nih.gov/articles/PMC1339981/)). These are the successes:

| Group | Treatment A | Treatment B |
|---|---:|---:|
| All patients | 273 of 350 (78%) | 289 of 350 (83%) |

B looks better. Now split the same patients by the size of the stone. Predict what you will see.

| Group | Treatment A | Treatment B |
|---|---:|---:|
| Small stones | 81 of 87 (93%) | 234 of 270 (87%) |
| Large stones | 192 of 263 (73%) | 55 of 80 (69%) |

A does better in **both** groups. Nothing was miscounted. Doctors gave A mostly to large stones, which are harder to treat, so A's total carries more hard cases. This reversal is called Simpson's paradox.

The lesson is not "always split the data". Split it when something affects both who got the treatment and how well they did. Here, stone size does both.

## A link is not a cause

Towns with more firefighters at a fire have more damage. Firefighters do not cause the damage. Large fires bring both. When two things move together, list the four explanations before you pick one:

1. The first causes the second.
2. The second causes the first.
3. Something else causes both.
4. It is chance, or it comes from how the cases were chosen.

## Look often enough and you will find something

Suppose that a test gives a false alarm 5 percent of the time when nothing is going on. Run one test and the risk is 5 percent. Run 20 separate tests, and the chance of at least one false alarm is

$$1 - 0.95^{20} \approx 0.64$$

About 64 percent. A study that checks 20 foods and reports the one that "raises risk" may have found only chance. Ask how many things were tested, and whether the authors named the question before they looked. *Mathematics* explains [hypothesis tests and p-values](../../mathematics/13-probability-statistics/06-hypothesis-tests.md) and [intervals that show uncertainty](../../mathematics/13-probability-statistics/05-lln-clt-confidence-intervals-bootstrap.md).

## Reasoning check

A headline says: "People who eat breakfast live longer. A survey of 50,000 adults proves it." Write three questions that could change your mind, and say what each answer would tell you.

<details><summary>Worked answer</summary>

Three good questions:

1. **What else differs between the groups?** People who eat breakfast may smoke less, earn more, or sleep better. If the gap disappears when you compare people with similar habits, breakfast was not the cause.
2. **How much longer, in actual years?** A gap of two weeks and a gap of five years need different reactions.
3. **How many habits did the survey test?** If breakfast was one of 40, a false alarm is likely, and another study should repeat it.

The size of the survey answers none of these. It makes the number precise. It does not make the groups comparable. The word "proves" is also wrong: a survey can support a claim about the world, not prove it.

</details>

## Key terms

- **Selection effect**: a pattern created by how the cases were chosen, not by what is being studied. A larger sample does not remove it.
- **Simpson's paradox**: a trend that appears in the combined data and reverses inside every group. It happens when the groups have different sizes and different difficulty.
- **Multiple comparisons**: testing many questions on the same data. The more tests you run, the more likely it is that at least one gives a false alarm.
- **Absolute change**: the difference between two actual rates or counts, such as from 1 in 1,000 to 2 in 1,000. It shows the size of an effect that "doubled" hides.

## Summary

- Ask who was counted and who is missing.
- Ask which average, and compared with what.
- A total can reverse when the groups differ.
- List four explanations before you call a link a cause.

## Review questions

1. A hospital has the highest death rate in the region. Is it the worst hospital?

   <details><summary>Answer</summary>

   Not necessarily. The best hospital may receive the sickest patients. Compare patients with similar conditions. This is the same trap as the kidney stones: the total mixes easy and hard cases.

   </details>

2. A company tests 20 versions of a page and announces that version 14 "won" with a 5 percent false alarm rate. What do you ask for?

   <details><summary>Answer</summary>

   A second test of version 14 alone, on new visitors. With 20 versions and no real difference, there is about a 64 percent chance that at least one looks like a winner. If version 14 wins again in a fresh test, the result means much more.

   </details>
