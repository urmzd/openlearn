# Problem set: translate, test, repair, prove

These problems cover chapters 2 to 4. Work each one on paper first. Write the form before you judge the topic, because it is easy to call an argument good when you like its conclusion.

> **Learning objectives**
> - Move between everyday sentences and symbols in both directions.
> - Judge validity and soundness separately, and repair an argument that fails.
> - Write a short proof about numbers and about an everyday claim.

## Translate

**q1.** Let $S$ be "you study" and $P$ be "you pass". Write each sentence in symbols. (a) You pass if you study. (b) You pass only if you study. (c) You do not pass unless you study.

<details><summary>Answer</summary>

(a) $S \Rightarrow P$. (b) $P \Rightarrow S$. (c) $\lnot S \Rightarrow \lnot P$, which is the contrapositive of (b), so (b) and (c) make the same claim. A common mistake is to give (a) and (b) the same arrow. In (a), study is enough. In (b), study is required and may not be enough.

</details>

**q2.** Write the exact opposite of each sentence in words. (a) All the lights are off. (b) Some of the files are missing. (c) If you call, she answers. (d) The box is heavy and fragile.

<details><summary>Answer</summary>

(a) At least one light is on. (b) No files are missing. (c) You call, and she does not answer. (d) The box is not heavy, or it is not fragile. A common mistake in (a) is "all the lights are on", which is a stronger claim. In (d), "not heavy and not fragile" is also too strong.

</details>

**q3.** What is the difference between "every lock has a key that opens it" and "there is a key that opens every lock"? Write both in symbols, with $O(k, l)$ for "key $k$ opens lock $l$".

<details><summary>Answer</summary>

The first is $\forall l\,\exists k\,O(k, l)$: each lock has some key. The second is $\exists k\,\forall l\,O(k, l)$: one master key opens them all. The second implies the first. The first does not imply the second.

</details>

**q4.** "A driving license is necessary but not sufficient to rent this car." Say it with "if", and give an example of a person that the sentence allows.

<details><summary>Answer</summary>

"If you can rent this car, you have a license." It is not true that everyone with a license can rent it. The sentence allows a person who has a license and is refused, perhaps because they are under 21. It does not allow a person who rents the car without a license.

</details>

## Valid or not, sound or not

For q5 to q9, say whether the argument is valid. If it is not, give a countermodel. If it is, say whether it is sound.

**q5.** All metals conduct electricity. Copper is a metal. So copper conducts electricity.

<details><summary>Answer</summary>

Valid, by the rule for "all". Sound, because both premises are true.

</details>

**q6.** All metals conduct electricity. This wire conducts electricity. So this wire is metal.

<details><summary>Answer</summary>

Invalid. Countermodel: a wire made of graphite conducts electricity and is not a metal. Both premises are true and the conclusion is false.

</details>

**q7.** If it is a weekend, the bank is closed. It is not a weekend. So the bank is open.

<details><summary>Answer</summary>

Invalid. This denies the antecedent. Countermodel: a public holiday on a Tuesday. The premise says when the bank is closed for one reason, and there can be others.

</details>

**q8.** Every even number is divisible by 4. 6 is even. So 6 is divisible by 4.

<details><summary>Answer</summary>

Valid and not sound. The step holds. The first premise is false, and 6 itself is the counterexample. A false conclusion from a valid step always means that a premise is false, so you can use one to find the other.

</details>

**q9.** Either the printer is out of paper or it is broken. If it is out of paper, it cannot print. If it is broken, it cannot print. So it cannot print.

<details><summary>Answer</summary>

Valid, by cases. Whether it is sound depends on the first premise. If the printer is only switched off, neither option is true. It still cannot print, so here the conclusion is true and the argument is unsound.

</details>

## Find and repair

**q10.** "Every successful product was once laughed at. People are laughing at my product. So it will be successful." Name the flaw. Then write a version that is honest and still useful to the speaker.

<details><summary>Answer</summary>

Turning "all" around, or affirming the consequent. The first premise says $\text{successful} \Rightarrow \text{laughed at}$, and the argument needs the reverse. The first premise is also doubtful, and many failed products were laughed at too. Honest version: "Being laughed at does not show that a product will fail, because some successful products were laughed at." It is a smaller claim, and it is true.

</details>

**q11.** "Banning cars from the center will help shops, because it worked in one city." Write the argument with its hidden premise. Then add a qualifier and a rebuttal.

<details><summary>Answer</summary>

1. A car ban was followed by better trade for shops in city X. (Premise)
2. The ban was the cause. (Added)
3. Our city is like city X in the ways that matter. (Added)
4. So a ban will **probably** help our shops, **unless** most of our customers come from places without public transport. (Conclusion, with a qualifier and a rebuttal)

Line 3 is the warrant. It is the line to check, and the rebuttal says how.

</details>

**q12.** "Science is always changing its mind. So we should not trust science." Where does it fail: the step, a premise, a word, or the point?

<details><summary>Answer</summary>

Mostly the step. It needs a hidden premise: "do not trust anything that changes its mind". Written down, almost nobody accepts it, because changing your mind when the evidence changes is a good sign. "Always changing" also grows the claim. Some results change often, and many have been stable for a long time.

</details>

## Prove

**q13.** Prove that if the product of two whole numbers is odd, then both numbers are odd.

<details><summary>Answer</summary>

Contrapositive. Suppose that the numbers are not both odd. Then at least one is even, so call it $a = 2k$, and call the other $b$. The product is $ab = 2kb = 2(kb)$, which is even. So if the numbers are not both odd, the product is not odd. That is the contrapositive of the claim. Notice the opposite of "both are odd": it is "at least one is even", and not "both are even".

</details>

**q14.** A town has more than 366 people. Prove that two of them share a birthday, counting only the day and the month. Which kind of proof did you use?

<details><summary>Answer</summary>

Contradiction. Suppose that no two people share a birthday. Then each person uses up a different date. There are at most 366 dates in a year, so the town has at most 366 people. But it has more than 366. That is impossible, so two people share a birthday. The proof does not say who they are. It shows that they exist. *Mathematics* calls this idea the pigeonhole principle.

</details>

**q15.** A manager says: "Every project is our top priority." Introduce a contradiction, and state exactly what it shows.

<details><summary>Answer</summary>

Take "top priority" to mean "it comes before every other project". Let A and B be two different projects. By the claim, A comes before B, and B comes before A. That is impossible. So, if there are at least two projects, they cannot all be the top priority **in that sense**. The manager can escape by using the words in another way, such as "every project is important". Then the claim is possible, and it no longer tells you what to do first.

</details>

## Summary

- Write the form first, then judge the topic.
- A false conclusion from a valid step tells you that a premise is false.
- Repair an argument before you reject it: add the hidden premise, a qualifier, and the case that would break it.

For more problems with numbers, sets, and quantifiers, work the [sets and logic](../../mathematics/11-discrete-math-1/03-problem-set/02-sets-logic-and-counting.md) and [proof](../../mathematics/11-discrete-math-1/03-problem-set/03-proofs-induction-and-invariants.md) problems in *Mathematics*.
