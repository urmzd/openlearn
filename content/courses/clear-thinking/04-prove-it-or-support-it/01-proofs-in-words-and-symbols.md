# Proofs in words and symbols

Logic and mathematics use the same few proofs. Once you know how each one opens and closes, you can write it about numbers or about a missing key. This section puts the wording beside the symbols, with one example from each world.

> **Learning objectives**
> - Write the first and last line of six kinds of proof.
> - Introduce a contradiction into an argument, and say exactly what it shows.
> - Catch a proof that starts from its own conclusion.

## Six openings and closings

| Proof, and what it shows | Open with | Close with |
|---|---|---|
| **Direct:** $P \Rightarrow Q$ | "Suppose that $P$." | "So $Q$." |
| **Contrapositive:** $P \Rightarrow Q$ | "Suppose that $Q$ is false." | "So $P$ is false." |
| **Contradiction:** $P$ | "Suppose, for the sake of argument, that $P$ is false." | "That gives $R$ and $\lnot R$, which is impossible. So $P$." |
| **Counterexample:** not every $x$ has $P$ | "Take this one, $c$." | "$P(c)$ is false." |
| **Cases:** $P$ | "There are only two cases, $A$ or $B$." | "In each case, $P$." |
| **If and only if:** $P \iff Q$ | "First, suppose $P$." Later: "Now suppose $Q$." | "So each gives the other." |

The opening matters most. It tells the reader what you are assuming and what you still owe them. *Mathematics* works through the same methods in [Discrete Math 1](../../mathematics/11-discrete-math-1/README.md), with a table for choosing between them.

## The same proof twice

**Contrapositive.**

| | Everyday | Mathematics |
|---|---|---|
| Claim | If the parcel was delivered, someone signed for it. | If $n^2$ is even, then $n$ is even. |
| Suppose the end is false | Nobody signed. | $n$ is odd, so $n = 2k + 1$. |
| Reason | The driver never leaves a parcel without a signature. | $n^2 = 4k^2 + 4k + 1 = 2(2k^2 + 2k) + 1$, which is odd. |
| So the start is false | The parcel was not delivered. | $n^2$ is not even. |

**Cases.**

| | Everyday | Mathematics |
|---|---|---|
| Claim | We will miss the start. | $n^2 + n$ is even for every whole number $n$. |
| The only cases | We take the bus or the train. | $n$ is even or $n$ is odd. |
| Case 1 | The bus arrives at 9:10, and the start is at 9:00. | If $n$ is even, $n(n + 1)$ has an even factor. |
| Case 2 | The train arrives at 9:05. | If $n$ is odd, $n + 1$ is even, so $n(n + 1)$ has an even factor. |
| So | Either way, we miss it. | Either way, it is even. |

The mathematical column is certain, because the definitions leave no other case. The everyday column is only as good as its premises. A taxi is a third case, and one careless driver breaks the first proof. **The steps are the same. The difference is how sure you can be of the premises.**

## How to introduce a contradiction

This is the strongest move in an argument, because you use only what the other person already accepts.

1. **State their premises**, in words that they agree with. You do not have to believe them.
2. **Reason with valid steps only.**
3. **Reach a statement and its opposite**, in the same sense and about the same time.
4. **Conclude that the premises cannot all be true.** At least one must go.
5. **Ask which one they give up.** The contradiction does not choose for them, or for you.

In symbols, if $A_1, A_2, \dots, A_n$ lead to $R \land \lnot R$, then $\lnot(A_1 \land A_2 \land \dots \land A_n)$. By De Morgan's law, that is "not $A_1$, or not $A_2$, or ... or not $A_n$".

Here is one. A help desk says three things:

| Line | Statement | Reason |
|---|---|---|
| 1 | We answer every message on the day it arrives. | Their premise |
| 2 | Nobody answers messages on a Sunday. | Their premise |
| 3 | A message arrived last Sunday. | Their premise |
| 4 | That message was answered on Sunday. | From 1 and 3 |
| 5 | That message was not answered on Sunday. | From 2 |
| 6 | Lines 4 and 5 contradict each other, so 1, 2, and 3 are not all true. | Contradiction |

You have not shown which line is false. Perhaps the promise covers working days only, or somebody does work on Sundays. You have shown that they cannot keep all three, and that is enough to ask a good question.

**A contradiction is exact.** It is $R$ and $\lnot R$, with every word used the same way. These are not contradictions:

- **Tension.** "He is kind, and he was rude today." People can be both.
- **A gap.** A rule book that does not cover a case is incomplete. It does not contradict itself.
- **A double standard.** "My mistake was an accident, and yours was careless." That is unfair, and both statements could be true. Ask for the reason behind the difference.

If you call a tension a contradiction, the other person needs only one way for both to be true, and your argument is gone.

## A proof that runs backward

Here is a "proof" that $1 = -1$.

1. Suppose that $1 = -1$.
2. Square both sides: $1 = 1$.
3. That is true. So line 1 is true.

Find the broken step before you read on.

Each line follows from the one before it. The flaw is at the end. The lines show "if $1 = -1$, then $1 = 1$". Concluding line 1 from line 2 is affirming the consequent. **You can reach a true statement from a false one**, so arriving somewhere true proves nothing about where you started.

The everyday version is common: "Suppose that he is guilty. Then he would have been nervous. He was nervous. So he is guilty." When you check a proof, ask of every line: "Do I know this, or am I still supposing it?" You may use the claim as a starting point only when you are looking for a contradiction.

## Words that carry a proof

| Phrase | What it promises |
|---|---|
| "Let $n$ be any whole number." | The reader may choose $n$, so you may assume nothing special about it. |
| "Suppose that..." | This is not known. It holds until I say otherwise. |
| "Since..." | You already have this. I am using it now. |
| "It follows that..." | The lines above are enough. |
| "In either case..." | I have covered all the cases. |
| "Clearly..." | Nothing. Give the reason or delete the word. |

## Reasoning check

1. Write an everyday proof by contrapositive of "If the server had restarted, the log would show it. The log shows nothing."
2. Someone says: "Every rule has an exception." Introduce a contradiction.
3. What exactly does your answer to 2 show?

<details><summary>Worked answer</summary>

1. Claim: if the server restarted, the log shows it. Suppose that the log shows nothing. A restart always writes a line to the log. So the server did not restart. The premise to check is "always". A crash that also damages the log would break it.
2. Take the claim as true. It is itself a rule: "every rule has an exception". So it has an exception, which means that some rule has **no** exception. But the claim says that every rule has one. Both cannot be true, so the claim is false.
3. It shows that "every rule has an exception" cannot be true, if it counts as a rule itself. It does not show that most rules lack exceptions. "Most rules have exceptions" survives untouched, and it is probably what the person meant. State the version you defeated and the version that is left.

</details>

## Key terms

- **Reductio ad absurdum**: showing that a set of statements leads to a contradiction, so that they cannot all be true. It does not say which one is false.
- **Contradiction**: a statement together with its exact opposite, in the same sense. Two claims that are hard to combine, or a rule with a gap, are not contradictions.

## Summary

- Each kind of proof has a fixed opening and closing, in words and in symbols.
- To introduce a contradiction, use the other side's premises and valid steps only.
- A contradiction shows that something must go, and not which thing.
- Never prove a claim by starting from it and arriving at something true.

## Review questions

1. In a proof by cases, what must you check that the cases themselves do not show?

   <details><summary>Answer</summary>

   That there are no other cases. For whole numbers, "even or odd" is complete by definition. For decisions in life, the list is usually incomplete, and the missing case is where the argument fails.

   </details>

2. You show that your opponent's three beliefs contradict each other. They drop the one you care least about. Did your argument work?

   <details><summary>Answer</summary>

   Yes. It showed that the three could not stand together, and now they do not. If you wanted to defeat a particular belief, you need a separate reason why that one is the weakest. The contradiction alone gave them a free choice.

   </details>
