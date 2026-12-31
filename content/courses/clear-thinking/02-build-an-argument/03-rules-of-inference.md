# Rules you can rely on

A long argument is a chain of short steps. If each step follows a rule that never fails, the whole chain holds. A small set of rules covers most arguments you will meet.

> **Learning objectives**
> - Name and use seven rules of inference in words and in symbols.
> - Prove that a rule works with a truth table.
> - Show that a step fails by building one case that breaks it.

## Seven steps that never fail

The symbol $\therefore$ means "therefore". A comma separates premises.

| Rule | In words | In symbols |
|-----|--------|--------|
| Modus ponens | If P, then Q. P is true. So Q. | $P \Rightarrow Q$, $P$ $\therefore$ $Q$ |
| Modus tollens | If P, then Q. Q is false. So P is false. | $P \Rightarrow Q$, $\lnot Q$ $\therefore$ $\lnot P$ |
| Chain | If P, then Q. If Q, then R. So if P, then R. | $P \Rightarrow Q$, $Q \Rightarrow R$ $\therefore$ $P \Rightarrow R$ |
| Elimination | P or Q. Not P. So Q. | $P \lor Q$, $\lnot P$ $\therefore$ $Q$ |
| Cases | P or Q. If P, then R. If Q, then R. So R. | $P \lor Q$, $P \Rightarrow R$, $Q \Rightarrow R$ $\therefore$ $R$ |
| Join | P. Q. So P and Q. | $P$, $Q$ $\therefore$ $P \land Q$ |
| Apply | All A are B. This is an A. So this is a B. | $\forall x\,(A(x) \Rightarrow B(x))$, $A(c)$ $\therefore$ $B(c)$ |

The same rules carry everyday reasoning and mathematics:

| Everyday | Mathematics |
|---|---|
| **Modus tollens.** If the battery worked, the light would be on. It is off. So the battery does not work. | If $n$ were divisible by 6, it would be even. 15 is not even. So 15 is not divisible by 6. |
| **Elimination.** The keys are in the car or in the house. They are not in the car. So they are in the house. | $x^2 = 9$, so $x = 3$ or $x = -3$. We know that $x > 0$. So $x = 3$. |
| **Cases.** If we drive, we arrive late. If we walk, we arrive late. We will do one or the other. So we arrive late. | If $n$ is even, $n^2 + n$ is even. If $n$ is odd, $n^2 + n$ is even. Every whole number is one or the other. So $n^2 + n$ is always even. |

Elimination and cases need a complete list. If the keys could be at work, the first premise is false and the rule cannot help you.

## Prove that a rule works

A step is valid if no case makes every premise true and the conclusion false. With two statements there are only four cases, so you can check them all. Here is modus tollens, with T for true and F for false:

| $P$ | $Q$ | $P \Rightarrow Q$ | $\lnot Q$ | Both true? | $\lnot P$ |
|---|---|---|---|---|---|
| T | T | T | F | no | F |
| T | F | F | T | no | F |
| F | T | T | F | no | T |
| F | F | T | T | **yes** | **T** |

Only the last row makes both premises true, and there the conclusion is true. No row breaks the rule, so it is valid. This is a proof, not a set of examples, because the four rows are every possible case.

## Show that a step fails

To show that a step is invalid, you need one case where the premises are true and the conclusion is false. Such a case is a **countermodel**.

Take "If P, then Q. Q. So P."

1. You want the conclusion false, so let $P$ be false.
2. You want the premise $Q$ true, so let $Q$ be true.
3. Check the other premise: $P \Rightarrow Q$ is true when $P$ is false.

Both premises are true and the conclusion is false, so the step is invalid. Now give it a story: "If it rained, the street is wet. The street is wet. So it rained." A street cleaner has just passed.

Start from the end: make the conclusion false, then try to make the premises true. If you succeed, the argument is invalid. If you can show that it is impossible, the argument is valid.

## Join the steps

Three premises:

1. If the report is right, sales fell. $R \Rightarrow S$
2. If sales fell, the bonus was cut. $S \Rightarrow B$
3. The bonus was not cut. $\lnot B$

What follows? Try it before you read on.

4. If the report is right, the bonus was cut. $R \Rightarrow B$ (chain, lines 1 and 2)
5. The report is not right. $\lnot R$ (modus tollens, lines 3 and 4)

Every line is a premise or has a rule and line numbers beside it. Anyone who rejects line 5 must reject line 1, 2, or 3. That is the use of a derivation: it moves the disagreement to a premise that you can check.

## Reasoning check

For each argument, name the rule, or build a countermodel.

1. If the alarm rings, the door is open. The door is closed. So the alarm is not ringing.
2. If the alarm rings, the door is open. The alarm is not ringing. So the door is closed.
3. Either the pump or the valve failed. The pump failed. So the valve did not fail.

<details><summary>Worked answer</summary>

1. Modus tollens. Valid.
2. Invalid. Countermodel: the alarm is broken or switched off, and the door is open. The first premise can still be true, because it speaks only about times when the alarm rings.
3. Invalid. "Or" allows both. Countermodel: both failed. To make the step valid, you need another premise, "they did not both fail", and then you must support it.

</details>

## Key terms

- **Modus ponens**: the rule that from "if P, then Q" and P you may conclude Q.
- **Modus tollens**: the rule that from "if P, then Q" and not Q you may conclude not P. It is how a failed prediction counts against an explanation.
- **Disjunctive syllogism**: the rule that from "P or Q" and not P you may conclude Q. It is only as good as the claim that no other option exists. This section calls it elimination.
- **Countermodel**: a case in which every premise is true and the conclusion is false. One is enough to show that an argument is invalid.
- **Derivation**: a numbered list in which each line is a premise or follows from earlier lines by a named rule.

## Summary

- Seven short rules carry most arguments, in daily life and in mathematics.
- Check every case to prove that a rule works. Find one case to show that a step fails.
- Write a rule and line numbers beside each step.

## Review questions

1. The [forty primes in chapter 4](../04-prove-it-or-support-it/README.md) do not prove a pattern. Why do four rows of a truth table prove a rule?

   <details><summary>Answer</summary>

   The table lists every case that can exist: each statement is either true or false, and all combinations are there. The forty examples are a small part of an endless list. A check of every case is a proof. A check of many cases is evidence.

   </details>

2. A scientist's theory predicts a bright line, and no line appears. Which rule applies, and what exactly follows?

   <details><summary>Answer</summary>

   Modus tollens. But the full premise is usually "if the theory is right **and** the instrument works, a line appears". So what follows is that the theory is wrong **or** the instrument does not work. The rule tells you that something is wrong. You need another test to learn which.

   </details>
