# From words to symbols

Ordinary sentences hide their logic. Symbols show it. You do not need them for every argument. You need them when two people read the same sentence and hear different claims.

> **Learning objectives**
> - Translate everyday sentences into symbols, and read symbols back as words.
> - Tell a necessary condition from a sufficient one.
> - Write the exact opposite of a sentence with "all", "some", "and", "or", or "if".

This guide uses the same symbols as *Mathematics*. That book defines them with [truth tables and quantifiers](../../mathematics/11-discrete-math-1/03-problem-set/01-tools-and-worked-proof.md). Here the work is the wording.

## Five small words

Let $P$ and $Q$ stand for complete statements, such as "it is raining" and "the match is on".

| Symbol | Read it as | True when |
|---|---|---|
| $\lnot P$ | not $P$ | $P$ is false |
| $P \land Q$ | $P$ and $Q$ | both are true |
| $P \lor Q$ | $P$ or $Q$, or both | at least one is true |
| $P \Rightarrow Q$ | if $P$, then $Q$ | every case except $P$ true and $Q$ false |
| $P \iff Q$ | $P$ if and only if $Q$ | both true, or both false |

**"Or" includes both.** In logic, "tea or coffee" allows both. If you mean only one, say "but not both".

**"But" means "and".** "She is young but experienced" is $P \land Q$. The word "but" adds surprise, and the symbols drop it. Symbols keep what is claimed and lose the tone.

## The many ways to say "if"

These sentences all mean $P \Rightarrow Q$. Read them until they feel the same:

| Sentence, with $P$ = "you vote" and $Q$ = "you are registered" | Symbols |
|---|---|
| If you vote, you are registered. | $P \Rightarrow Q$ |
| You vote **only if** you are registered. | $P \Rightarrow Q$ |
| Voting is **sufficient** to show that you are registered. | $P \Rightarrow Q$ |
| Being registered is **necessary** for voting. | $P \Rightarrow Q$ |
| You do not vote **unless** you are registered. | $\lnot Q \Rightarrow \lnot P$, which is the same claim |

"If" and "only if" point in opposite directions. "You pass **if** you score 50" says that 50 is enough. "You pass **only if** you score 50" says that you need 50, and perhaps something else too. When both hold, write "if and only if".

## Necessary and sufficient

- A **sufficient** condition is enough on its own. Rain is sufficient for a wet street.
- A **necessary** condition is required. A ticket is necessary to enter.

Many arguments fail because one is taken for the other. "You need oxygen to have a fire. There is oxygen here. So there will be a fire." Oxygen is necessary and not sufficient.

To test a condition, ask two questions. Can you have the result without it? If so, it is not necessary. Can you have it without the result? If so, it is not sufficient.

## All, some, and none

Statements about groups need a variable. Let $A(x)$ mean "$x$ is an athlete" and $T(x)$ mean "$x$ is tall".

| Sentence | Symbols | In plain steps |
|---|---|---|
| All athletes are tall. | $\forall x\,(A(x) \Rightarrow T(x))$ | For anyone at all: if they are an athlete, they are tall. |
| Some athletes are tall. | $\exists x\,(A(x) \land T(x))$ | There is someone who is an athlete and is tall. |
| No athletes are tall. | $\forall x\,(A(x) \Rightarrow \lnot T(x))$ | For anyone at all: if they are an athlete, they are not tall. |
| Not all athletes are tall. | $\exists x\,(A(x) \land \lnot T(x))$ | There is someone who is an athlete and is not tall. |
| Only athletes are tall. | $\forall x\,(T(x) \Rightarrow A(x))$ | For anyone at all: if they are tall, they are an athlete. |

"All" goes with "if". "Some" goes with "and". "Only" turns the arrow around, so "only athletes are tall" and "all athletes are tall" are different claims.

One result surprises people. "All my yachts are blue" is true if you have no yachts, because nothing breaks the rule. Before you accept an "all" claim, ask whether there are any.

## The order changes the claim

"Everybody loves somebody" can be read two ways:

- $\forall x\,\exists y\,L(x, y)$: each person has someone that they love, and it may be a different someone each time.
- $\exists y\,\forall x\,L(x, y)$: there is one person whom everybody loves.

The second is a much bigger claim. If a sentence has both "every" and "some", ask: is it the same one each time?

## Say the exact opposite

To disagree with a claim, you must deny that claim and not a stronger one. The opposite of "all the trains are late" is not "no trains are late". It is "at least one train is not late".

| Claim | Exact opposite | Symbols |
|---|---|---|
| All A are B. | Some A is not B. | $\lnot \forall x\,P(x) \iff \exists x\,\lnot P(x)$ |
| Some A are B. | No A are B. | $\lnot \exists x\,P(x) \iff \forall x\,\lnot P(x)$ |
| P and Q | Not P, or not Q | $\lnot(P \land Q) \iff \lnot P \lor \lnot Q$ |
| P or Q | Neither P nor Q | $\lnot(P \lor Q) \iff \lnot P \land \lnot Q$ |
| If P, then Q | P, and yet not Q | $\lnot(P \Rightarrow Q) \iff P \land \lnot Q$ |

The last row matters in arguments. To defeat "if you work hard, you succeed", you need one person who worked hard and did not succeed. Someone who succeeded without hard work does not touch the claim.

## Reasoning check

Translate each sentence. Then write its exact opposite in words.

1. "You may enter only if you have a badge."
2. "Some of the reports are wrong."
3. "Every student has read a book on the list."

<details><summary>Worked answer</summary>

1. Let $E$ be "you may enter" and $B$ be "you have a badge". It says $E \Rightarrow B$. The opposite is $E \land \lnot B$: you may enter and you have no badge. Notice that a person with a badge who is refused does not break the rule.
2. $\exists x\,(R(x) \land W(x))$. The opposite is $\forall x\,(R(x) \Rightarrow \lnot W(x))$: none of the reports is wrong.
3. This has two readings. The usual one is $\forall s\,\exists b\,\text{Read}(s, b)$: each student has read at least one book, perhaps a different one each time. Its opposite is $\exists s\,\forall b\,\lnot\text{Read}(s, b)$: some student has read none of the books. The other reading, that all of them read the same book, is $\exists b\,\forall s\,\text{Read}(s, b)$. If it matters, ask which one the speaker means.

</details>

## Key terms

- **Necessary condition**: something without which the result cannot happen. In $P \Rightarrow Q$, $Q$ is necessary for $P$.
- **Sufficient condition**: something that guarantees the result on its own. In $P \Rightarrow Q$, $P$ is sufficient for $Q$.
- **Vacuous truth**: the truth of an "all" or "if" claim that has no cases to test. "All my yachts are blue" is true for a person with no yachts.

## Summary

- "Only if" and "necessary" put the condition after the arrow.
- "All" goes with "if", and "some" goes with "and".
- The order of "every" and "some" changes the claim.
- The opposite of "if P, then Q" is "P and not Q".

## Review questions

1. "I will come unless it rains." It does not rain, and he does not come. Did he break his word? It rains, and he comes. Did he break his word?

   <details><summary>Answer</summary>

   The sentence says that if it does not rain, he comes: $\lnot R \Rightarrow C$. In the first case it did not rain and he did not come, so he broke it. In the second case it rained, and the sentence promises nothing about that, so he did not. Many people hear "and if it rains, I will not come" as well. If that matters, ask.

   </details>

2. A study finds that every person who recovered had taken the drug. A headline says that everyone who takes the drug recovers. What went wrong?

   <details><summary>Answer</summary>

   The study says $\text{recovered} \Rightarrow \text{took the drug}$. The headline says $\text{took the drug} \Rightarrow \text{recovered}$. The arrow was turned around. In the study the drug looks necessary, and the headline calls it sufficient. Perhaps everyone took the drug, including the people who did not recover.

   </details>
