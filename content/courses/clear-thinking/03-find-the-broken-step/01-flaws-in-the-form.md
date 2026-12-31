# Flaws in the form

Some arguments fail whatever they are about. You can delete every topic word and the flaw is still there. These are called formal fallacies, and one case that breaks the form settles it for good.

> **Learning objectives**
> - Recognize eight broken forms, in words and in symbols.
> - Break each one with a countermodel.
> - Explain why a chain of "probably" steps can end in "probably not".

## Eight broken forms

| The flaw and its form | A case that breaks it |
|---|---|
| **Affirming the consequent.** $P \Rightarrow Q$, and $Q$, so $P$. | If it is a dog, it has four legs. It has four legs. It is a cat. |
| **Denying the antecedent.** $P \Rightarrow Q$, and $\lnot P$, so $\lnot Q$. | If it is a dog, it has four legs. It is not a dog. It is a cat, and it has four legs. |
| **Affirming one option.** $P \lor Q$, and $P$, so $\lnot Q$. | He plays piano or guitar. He plays piano. He also plays guitar. |
| **Turning "all" around.** All A are B, so all B are A. | All cats are animals. Not all animals are cats. |
| **Undistributed middle.** All A are B, and all C are B, so all C are A. | All cats are animals. All dogs are animals. No dog is a cat. |
| **Some and some.** Some A are B, and some B are C, so some A are C. | Some women are doctors. Some doctors are men. No woman is a man. |
| **Swapping "every" and "some".** $\forall x\,\exists y\,R(x, y)$, so $\exists y\,\forall x\,R(x, y)$. | Every person has a mother. No one person is everybody's mother. |
| **Moving "must".** It must be that if P, then Q. P is true. So it must be that Q. | If she saw rain, there was rain. She saw rain. The day could still have been dry. |

The first two are the ones you will meet every week. Compare them with the rules that work:

| | Works | Fails |
|---|---|---|
| You know P | P, so Q | Not P, so not Q |
| You know Q | Not Q, so not P | Q, so P |

## The two hardest to see

**Swapping "every" and "some".** "Every problem has a cause, so there is one cause behind every problem." The first half says that each problem has some cause, perhaps a different one each time. The second half says that a single cause explains them all. It is a much larger claim, and nothing in the first half supports it. The words look almost the same, which is why the step is easy to miss. The section on [symbols](../02-build-an-argument/02-words-to-symbols.md) shows the two orders side by side.

**Moving "must".** "If she saw rain, then it must have rained. She saw rain. So it had to rain that day." The first sentence is right: seeing rain guarantees that there was rain. The word "must" describes the **link**. The conclusion moves it to the **event**, as if the weather had no choice. It did rain. It did not have to. Whenever a conclusion says "must", "had to", or "impossible", check that the premises say it about the same thing.

## "Probably" does not chain

The step called "chain" in the [last chapter](../02-build-an-argument/03-rules-of-inference.md) works for "always". It does not work for "usually".

Suppose that a plan has five steps, and that each one works 9 times in 10 when the step before it has worked. Every step is "very likely". Predict the chance that the whole plan works, then check:

$$0.9 \times 0.9 \times 0.9 \times 0.9 \times 0.9 = 0.9^5 \approx 0.59$$

It is about 59 percent. With seven steps it is about 48 percent, which is worse than a coin toss. A story with many likely steps can be an unlikely story. Each added detail makes a story feel more real, and makes it less probable.

## How to break a form yourself

1. Replace the topic words with letters.
2. Choose a topic you know well: animals, numbers, or days of the week.
3. Pick words that make the conclusion clearly false.
4. Adjust them until every premise is clearly true.
5. Say it back: "By the same reasoning, all dogs are cats."

Step 5 is the friendliest way to show someone a flaw. You do not say that their conclusion is false. You show that their reasoning would also prove something that nobody believes.

## Reasoning check

Find the form, name the flaw, and give a case that breaks it.

1. "Successful people wake up early. I wake up early. So I will be successful."
2. "If the vaccine were dangerous, there would be warnings. It is not dangerous, so there are no warnings."
3. "Everyone in the office has a favorite café, so there must be a café that everyone in the office likes best."

<details><summary>Worked answer</summary>

1. All S are E. I am E. So I am S. This is the undistributed middle, or affirming the consequent if you write it with "if". It breaks with: all fish swim, I swim, so I am a fish.
2. $D \Rightarrow W,\ \lnot D$, so $\lnot W$. Denying the antecedent. It breaks with a safe medicine that carries warnings about rare side effects. Harmless things can have warnings.
3. $\forall x\,\exists y$, so $\exists y\,\forall x$. The order was swapped. It breaks with two people who have different favorites.

</details>

## Key terms

- **Formal fallacy**: an argument that fails because of its form, whatever its topic. One countermodel shows that the form cannot support any conclusion.
- **Affirming the consequent**: concluding P from "if P, then Q" and Q. It ignores the other ways that Q could come about.
- **Denying the antecedent**: concluding not Q from "if P, then Q" and not P. It ignores the other ways that Q could come about.
- **Undistributed middle**: concluding that two groups overlap because both belong to a third, larger group.
- **Quantifier shift**: moving from "each one has some" to "there is some one that each has". The order of "every" and "some" carries the meaning.

## Summary

- A broken form fails for every topic.
- To break a form, keep it and change the topic until the premises are true and the conclusion is false.
- Watch where "every", "some", and "must" stand.
- Likely steps multiply, so a long chain can be unlikely.

## Review questions

1. "All A are B. This is not a B. So this is not an A." Is it a flaw?

   <details><summary>Answer</summary>

   No. It is valid. "All A are B" means "if it is an A, it is a B", and this is modus tollens. It looks like the broken forms, so test it: try to find something that is an A and not a B while all A are B. You cannot.

   </details>

2. Why does a single silly example about cats defeat a serious argument about politics?

   <details><summary>Answer</summary>

   Validity depends only on the form. If the form can lead from true premises to a false conclusion once, then the form does not guarantee its conclusion. The political conclusion might still be true. This argument does not show it.

   </details>
