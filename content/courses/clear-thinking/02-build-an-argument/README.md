# Build an Argument

An argument is a list of statements in which some are meant to support another. Writing the list out is the fastest way to find out what you really claim.

This page gives you the whole idea in a few minutes. The sections after it slow down and teach the wording:

1. [Valid, sound, and true](01-valid-and-sound.md): three words that people mix up.
2. [From words to symbols](02-words-to-symbols.md): what "only if", "unless", "all", and "some" really claim.
3. [Rules you can rely on](03-rules-of-inference.md): the short steps that never fail, and how to prove it.
4. [Write the argument out](04-write-the-argument.md): from a paragraph to numbered lines that anyone can check.

> **Learning objectives**
> - Write an argument as numbered premises and one conclusion.
> - Decide whether a conclusion follows, separately from whether the premises are true.
> - Use "if, then" correctly and spot its two common reversals.

## Put it in steps

Here is a claim as people say it: "She must be home. Her lights are on."

Written as an argument:

1. Her lights are on.
2. If her lights are on, she is home.
3. So she is home.

Step 2 was hidden. Now you can see that it is the weak one: people leave lights on. The hidden step is where most everyday arguments fail, so write it down.

Ask two questions, always in this order:

1. **Does it follow?** Suppose that every premise is true. Can the conclusion still be false? If it cannot, the argument is valid.
2. **Are the premises true?** If the argument is valid and its premises are true, it is sound.

The argument about the lights is valid and probably not sound. That is progress: you no longer argue about whether she is home. You check how often she leaves the lights on.

## Use "if" with care

"If P, then Q" makes one promise: you will never find P without Q. It says nothing about what happens without P.

| P | Q | If P, then Q | If Q, then P |
|---|---|---|---|
| true | true | true | true |
| true | false | **false** | true |
| false | true | true | **false** |
| false | false | true | true |

The last two columns differ, so a rule and its reverse are different claims. This gives four patterns:

| Pattern | Example, from "if it rained, the street is wet" | Follows? |
|---|---|---|
| P, so Q | It rained, so the street is wet. | Yes |
| Not Q, so not P | The street is dry, so it did not rain. | Yes |
| Q, so P | The street is wet, so it rained. | No. A water main could have burst. |
| Not P, so not Q | It did not rain, so the street is dry. | No, for the same reason. |

The first yes and the second yes are the two rules you will use most. [Rules you can rely on](03-rules-of-inference.md) names them and proves that they work.

## Reasoning check

Four cards lie on a table. Each has a number on one side and a color on the other. You see **3**, **8**, **blue**, and **red**. The rule says: "If a card has an even number, its other side is blue." Which cards must you turn over to find out whether the rule is broken?

Write your answer before you open the next part.

<details><summary>Worked answer</summary>

Turn over **8** and **red**.

- **8** is even. If its other side is not blue, the rule is broken.
- **red** is not blue. If its other side is even, the rule is broken.
- **blue** cannot break the rule. The rule never said that only even cards are blue.
- **3** is not even, so the rule says nothing about it.

Fewer than one in ten people solved this in [Peter Wason's original study](https://en.wikipedia.org/wiki/Wason_selection_task). Most choose the blue card, because it could agree with the rule. A test must be able to disagree.

</details>

## Key terms

- **Premise**: a statement that an argument offers as support. If a premise is false, the argument gives no reason to accept its conclusion.
- **Hidden premise**: a step that an argument needs but does not state. Writing it down often shows the weak point.

## Summary

- Write the argument as steps, including the step that nobody said aloud.
- Ask whether it follows before you ask whether it is true.
- "If P, then Q" does not mean "if Q, then P".

## Review questions

1. Is this valid? "All birds can fly. Penguins are birds. So penguins can fly."

   <details><summary>Answer</summary>

   Yes. If both premises were true, the conclusion would have to be true. It is not sound, because the first premise is false. A valid argument can carry you to a false conclusion when you start from a false premise.

   </details>

2. "If the drug works, patients improve. The patients improved. So the drug works." Which pattern is this, and what is missing?

   <details><summary>Answer</summary>

   It is "Q, so P", which does not follow. Patients may improve for other reasons, for example because most colds end anyway. The missing part is a comparison with similar patients who did not get the drug.

   </details>
