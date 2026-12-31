# Prove It or Support It

Some claims can be proved. Most claims about the world can only be supported. If you use the wrong standard, you will either demand the impossible or accept too little.

This page helps you choose the standard and the method. Then [Proofs in words and symbols](01-proofs-in-words-and-symbols.md) shows how to write each one, and the [problem set](02-problem-set.md) covers chapters 2 to 4.

> **Learning objectives**
> - Decide whether a claim calls for a proof or for evidence.
> - Choose between a direct proof, a contrapositive, a contradiction, a counterexample, and an induction.
> - Explain why many examples cannot prove a claim about every case.

## Two standards

A **proof** shows that a conclusion must be true once you accept the starting points. It works where you control the definitions, as in mathematics and logic. No later discovery can undo a correct proof.

**Evidence** makes a claim more or less likely. It works for the world, where you never see every case. New evidence can change the answer, and that is a strength.

| Claim | Standard | Why |
|---|---|---|
| The sum of two even numbers is even. | Proof | "Even" has an exact definition that covers every case. |
| This bridge will hold 40 tonnes. | Evidence | It depends on real steel, real welds, and real weather. |
| All swans are white. | Evidence for, one case against | You cannot see every swan. One black swan ends the claim. |
| The defendant did it. | Evidence, to an agreed level | A court needs a decision, so it names the level in advance. |

"You cannot prove it" is therefore a weak objection to a claim about history or medicine. Ask how strong the evidence is, and what would count against it.

## Five ways to settle a claim

**1. Direct proof.** Start from the definitions and move forward. Two even numbers are $2a$ and $2b$. Their sum is $2a + 2b = 2(a + b)$, which is even.

**2. Contrapositive.** Prove "if not Q, then not P" in place of "if P, then Q". The two always agree, as the [table in chapter 2](../02-build-an-argument/README.md) shows. To prove "if $n^2$ is odd, then $n$ is odd", show that an even $n$ has an even square: $(2a)^2 = 2(2a^2)$.

**3. Contradiction.** Suppose that the claim is false and follow it until something impossible appears. Suppose that there is a largest whole number. Add one to it. You now have a larger whole number, so the supposition fails.

**4. Counterexample.** One case is enough to end a claim about every case. This is the cheapest test there is, so try it first.

**5. Induction.** Show that the claim holds for the first case, and that each case forces the next. Then it holds for all of them, like a row of dominoes. The sum of the first $n$ odd numbers is $n^2$. For $n = 1$ the sum is $1$. If the first $n$ odd numbers add to $n^2$, the next odd number is $2n + 1$, and $n^2 + 2n + 1 = (n + 1)^2$.

*Mathematics* teaches [direct proof and proof by contradiction](../../mathematics/11-discrete-math-1/README.md) and works through [induction and invariants](../../mathematics/11-discrete-math-1/03-problem-set/03-proofs-induction-and-invariants.md) in full.

## Why examples are not a proof

Take the formula $n^2 + n + 41$. Put in $n = 0$ and you get 41, which is prime. Put in 1, 2, and 3 and you get 43, 47, and 53, all prime. Keep going and it stays prime for every $n$ up to 39. That is forty successes in a row.

Before you read on, predict what happens at $n = 40$.

$$40^2 + 40 + 41 = 40(40 + 1) + 41 = 41 \times 41 = 1681$$

It is not prime. Forty good cases did not prove the pattern, and one bad case ended it.

Outside mathematics you often have only examples. They still count as evidence, above all when you looked hard for a failure and did not find one. State the limit: "it held in these cases" is honest, and "it always holds" is not.

## Reasoning check

For each claim, name the standard and the method you would try first.

1. "If a whole number is divisible by 6, it is divisible by 3."
2. "Every number that is divisible by 3 is divisible by 6."
3. "This training plan makes runners faster."
4. "No treaty in that century lasted more than ten years."

<details><summary>Worked answer</summary>

1. Proof, direct. A number divisible by 6 is $6a = 3(2a)$, so 3 divides it.
2. Counterexample. The number 9 is divisible by 3 and not by 6. The claim is false, and you need nothing else.
3. Evidence. Compare runners on the plan with similar runners on another plan. A single fast runner proves nothing, because that runner might have improved anyway.
4. Look for a counterexample. One treaty that lasted eleven years ends the claim. If you search a full list of treaties and find none, you have shown it for that list. It is only as complete as the list.

Claims 2 and 4 both use the word "no" or "every". When you see such a word, hunt for one failure before you do any other work.

</details>

## Key terms

- **Counterexample**: one case that breaks a claim about every case. It is enough to show that the claim is false, whatever number of cases agree with it.
- **Universal claim**: a claim about every case, often marked by words such as all, every, never, or no. One counterexample defeats it, and no number of examples proves it.
- **Standard of proof**: the level of support that people agree a claim must reach before they act on it. It should be named before the evidence arrives.

## Summary

- Proof settles claims about definitions. Evidence supports claims about the world.
- Try to find a counterexample before you try to prove anything.
- Many examples make a pattern plausible and do not make it certain.

## Review questions

1. A friend says, "Science has not proved it, so it is only an opinion." What went wrong?

   <details><summary>Answer</summary>

   It is a false choice between proof and opinion. Claims about the world can have strong evidence without a proof in the mathematical sense. The useful question is how strong the evidence is and what would change the answer.

   </details>

2. Why does induction prove a claim about every whole number when forty examples do not?

   <details><summary>Answer</summary>

   Examples check cases one at a time and leave the rest open. Induction proves a link: whenever one case holds, the next must hold. With a true first case, that link reaches every case. The forty primes had no such link, only a run of successes.

   </details>
