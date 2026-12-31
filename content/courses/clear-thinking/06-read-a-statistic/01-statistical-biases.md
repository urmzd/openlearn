# Statistical biases

A statistical bias pushes a result in one direction, even when everybody is honest and every sum is right. More data does not remove it. You have to know the pattern and ask the right question.

> **Learning objectives**
> - Recognize seven patterns that distort honest numbers.
> - Work a small example of each one by hand.
> - Name the question that exposes it.

## Extremes move back: regression to the mean

Ask 1,000 people to guess ten coin flips. By luck alone, about 55 of them get eight or more right. Call them the experts. Now test the experts again. What average do you expect?

Five. They had no skill, so their second score is ordinary. The best group got worse without any cause.

The same happens whenever a result mixes skill and luck. The best sales team this year will probably do less well next year. The worst will probably do better. This is **regression to the mean**, and it fools people who act in between:

- A manager praises the best team, and it gets worse. "Praise makes people lazy."
- The manager shouts at the worst team, and it gets better. "Shouting works."

Both teams were moving back anyway.

**Ask:** were these cases chosen because they were extreme? If so, compare them with similar extreme cases that nobody treated.

## Small groups swing: small samples

A small hospital has 15 births a day, and a large one has 45. Boys and girls are equally likely. In one year, which hospital has more days on which over 60 percent of the babies are boys?

Many people say "the same". The small one has about 55 such days, and the large one about 25. A small group moves far from the average more easily.

So the highest and the lowest rates on any list usually belong to small places. The town with the most cancer is often small. So is the town with the least. Before you look for a cause, look at the size.

**Ask:** how many cases is this based on? The psychologists Amos Tversky and Daniel Kahneman used this hospital question in [1974](https://doi.org/10.1126/science.185.4157.1124).

## What never got published: publication bias

One hundred teams test a treatment that does nothing. Each test has a 5 percent chance of a false alarm. About 5 teams find an "effect" and publish it. The other 95 find nothing, and their reports stay in a drawer.

You read five studies, and all five say that it works. Each team was honest. The library is still wrong.

The same thing can happen inside one study. If a team tests many measures, many groups, and many ways to clean the data, and reports only the one that worked, the reader sees one test in place of twenty.

**Ask:** was the study announced before the data came in? Is there a register of the ones that found nothing?

## The coin has no memory: the gambler's fallacy

A fair coin lands heads five times. Is tails "due"? The chance of tails is still 1 in 2. The run HHHHHH and the run HHHHHT each have the same chance, 1 in 64. After five heads, one is as likely as the other.

Independent events do not balance out. Over many flips, the five extra heads are not cancelled. They become a small part of a large number.

Two limits matter. Some events do have a memory: if four aces have left the pack, the next card cannot be an ace. And a very long run is evidence about the coin. After twenty heads in a row, stop asking about luck and look at the coin.

**Ask:** does the last result change the next one? If so, how?

## The question shaped the answer: response bias

Compare two questions:

1. "Do you agree that the city should repair its dangerous bridges?"
2. "Should the city spend 40 million on bridges, or on schools?"

The same person can say yes to the first and "schools" to the second. The first names no cost and calls the bridges dangerous. Answers also change with the order of the questions, with who is asking, and with what people are ashamed to admit.

**Ask:** what were the exact words? If a report does not show the question, you do not know what the answer means.

## The group is not the person: the ecological fallacy

Two districts vote. X is a party.

| | District 1 | District 2 |
|---|---|---|
| Rich voters | 80, and 40 choose X | 20, and 4 choose X |
| Poor voters | 20, and 20 choose X | 80, and 40 choose X |
| Total for X | 60 of 100 | 44 of 100 |

The richer district votes more for X. So do rich people like X more? Look again. In both districts, the **poor** voters choose X more often. Across both, 60 percent of poor voters choose X, and 44 percent of rich voters do.

What is true of districts can be the reverse of what is true of people. This is the **ecological fallacy**. The simpler version is just as common: "This group is better on average, so this member of it is better." An average describes a group. It does not describe the person in front of you.

**Ask:** is the claim about groups or about people, and which one did they measure?

## The target ate the measure: Goodhart's law

A call center wants happy customers. Short calls seem to go with happy customers, so it rewards short calls. Agents start to hang up on hard questions. Calls get shorter, and customers get angrier.

The measure was a good sign until people were paid to move it. The economist Charles Goodhart described the problem in 1975. The common wording, credited to the anthropologist Marilyn Strathern, is that a measure stops being a good measure when it becomes a target.

**Ask:** who gains when this number moves, and can they move it without doing the real work?

## Seven questions to keep

| Pattern | The question |
|---|---|
| Regression to the mean | Were these cases chosen because they were extreme? |
| Small samples | How many cases is this based on? |
| Publication bias | What did the studies that found nothing say, and where are they? |
| Gambler's fallacy | Does the last result change the next one? |
| Response bias | What were the exact words of the question? |
| Ecological fallacy | Is this about groups or about people? |
| Goodhart's law | Who gains when this number moves? |

These add to the traps in the [chapter opening](README.md): who is missing, which average, compared with what, totals that hide groups, and links that are not causes.

## Reasoning check

Name the pattern in each story. Then say what you would ask for.

1. A school puts its 20 lowest scorers in a special class. A year later their average is higher. The school says that the class works.
2. The five safest towns in the country all have fewer than 800 people. A magazine asks what their secret is.
3. A hospital is paid by how quickly patients leave the emergency room. Waiting times fall, and more patients come back the next day.

<details><summary>Worked answer</summary>

1. Regression to the mean. Some of the 20 had a bad day on the first test, so the group would rise anyway. Ask for the scores of similar pupils who did not get the class. The class may also work. This number does not show it.
2. Small samples. In a tiny town, one quiet year gives a perfect record. Look at the most dangerous towns on the list too: many of them will also be tiny. Ask for ten years of data, or combine small towns.
3. Goodhart's law. Speed was a sign of good care until it earned money. Ask for a measure that is hard to fake together with the first, such as how many patients return within a week.

</details>

## Key terms

- **Regression to the mean**: the tendency of an extreme result to be followed by a more ordinary one, when luck plays a part. It can look like the effect of whatever was done in between.
- **Publication bias**: a distorted picture of the evidence, because studies that find an effect are published more often than studies that find nothing.
- **Gambler's fallacy**: the belief that independent events must balance out soon, so that a result is "due" after a run of the opposite one.
- **Response bias**: a distortion in survey answers that comes from the wording, the order, the setting, or what people are willing to admit.
- **Ecological fallacy**: drawing a conclusion about single people from data about groups. The pattern among groups can be the reverse of the pattern among people.
- **Goodhart's law**: when a measure becomes a target, people change the measure without changing the thing it stood for, so it stops being a good measure.

## Summary

- Honest numbers can lean one way, and more data does not fix it.
- Extreme cases drift back, and small groups swing widely.
- You see the studies that were published and not the ones that were not.
- An average describes a group, and not a person.
- A rewarded number stops telling the truth.

## Review questions

1. An athlete appears on a magazine cover after the best season of their life, and then does worse. Is the cover unlucky?

   <details><summary>Answer</summary>

   No. The magazine chose the athlete because the season was extreme. Some of that season was skill and some was luck. The next one keeps the skill and draws new luck, so it is usually less extreme. The cover changed nothing.

   </details>

2. Publication bias and survivorship bias look alike. What do they share?

   <details><summary>Answer</summary>

   Both are selection effects. You see only the cases that passed a filter: the studies that were printed, or the companies that lasted. In both, the cure is to ask how many started and what happened to the rest.

   </details>
