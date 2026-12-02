# How People See and Decide

A screen works when a person can see its structure without reading it, find the next action without searching, and predict what the action will do. None of that depends on taste. It depends on how human vision groups shapes, how little working memory holds, how long a hand takes to reach a target, and what the person already believes about how software behaves.

This chapter gives you that machinery. Each principle comes with the limit it rests on, a small calculation or example, and the conditions under which it stops applying. Design advice that arrives without its mechanism ("use white space", "limit choices to seven") is how people end up applying a rule exactly where it does not hold.

> **Learning objectives**
> - Use the grouping principles (proximity, similarity, common region, continuity) to explain why a layout reads as it does.
> - Rank elements with preattentive attributes and check a hierarchy with the squint test.
> - Apply working-memory limits, Fitts's law, and the Hick-Hyman law with their conditions.
> - Explain a usability failure as a gap between a person's mental model and the system, using signifiers, mapping, and feedback.

## Before you begin

You need only [The Work and the Bar](../01-the-work-and-the-bar/README.md). The logarithms in this chapter are base 2; [Quantities and relationships](../../mathematics/01-quantities-and-relationships.md) in *Mathematics* covers the arithmetic. The primary reference is [Laws of UX](https://lawsofux.com/) by Jon Yablonski (free), which summarizes each principle with its source.

## Seeing structure before reading

Vision organizes a scene into groups in a fraction of a second, before any word is read. The rules it uses were described by the Gestalt psychologists in the early twentieth century, and an interface is laid out with them whether or not its designer knows them.

| Principle | What the eye does | Use in an interface |
|---|---|---|
| **Proximity** | Treats things that are close together as one group | A label sits closer to its own field than to the field above |
| **Similarity** | Treats things that look alike as the same kind | Everything that is tappable shares one color or shape; nothing else does |
| **Common region** | Treats things inside one boundary as one group | A card holds one appointment and its actions |
| **Continuity** | Follows a line or edge and expects more of the same along it | Left edges align, so a column reads as a list |
| **Figure and ground** | Separates an object from what is behind it | A dialog sits on a dimmed page; the page is no longer the subject |

Proximity is the strongest of these and the cheapest to use. Consider a form where each label is 16 pixels below the previous field and 16 pixels above its own field. The label belongs equally to both, and a person has to read to work out which. Change the spacing to 24 pixels above the label and 6 pixels below it. Nothing was added, and the form now reads as a stack of pairs.

![With 16 pixels above and below each label, a label belongs to both fields; with 24 above and 6 below, the form reads as a stack of label and field pairs.](figures/proximity.svg)

The same principle explains a common mistake. A border around every group is common region applied where proximity would have done the work. Each border is another line for the eye to process. Use space first, a background second, and a line last.

### Reasoning check

A settings page shows eight switches in a single evenly spaced column. Users report that they "cannot find anything." Predict the cheapest fix before reading on.

Sort the switches into two or three groups by subject, put more space between groups than within them, and give each group a short heading. Evenly spaced items tell the eye there is no structure, so the person must read all eight labels in order. Grouping lets them reject a whole group after reading one heading. You could test the change by timing how long it takes people to find one named setting in each version.

## Hierarchy and attention

A person does not read a screen from the top left to the bottom right. They scan, pulled by whatever differs most from its surroundings, and they stop when they find something that looks like what they came for. **Visual hierarchy** is the order in which elements win that attention. You set it; if you do not, it is set by accident.

A few properties are detected in parallel across the whole visual field, without effort: size, color, contrast, weight, orientation, and motion. These are **preattentive attributes**. One red item among gray items is found at once, however many gray items there are. The consequence is a budget: an attribute only signals importance while it is rare. A screen with five bold phrases, three colors of button, and two badges has spent each signal several times, and nothing stands out.

Rank the elements on a screen before you style them:

1. The one thing the person must see first, usually the primary action or the fact they came for.
2. The things they need in order to decide.
3. Everything else, which should be findable and quiet.

Then check the result with the **squint test**: blur your eyes, or blur a screenshot, until the text is unreadable. The shapes that survive are the hierarchy. If the largest, darkest shape is the logo or a decorative banner, the hierarchy belongs to the wrong element.

Motion is the strongest attribute and the most expensive. Anything that moves takes attention away from everything else, including the task. Use it to answer a person's action ("your tap did this") and almost never to decorate.

## Memory: show, do not ask people to remember

**Working memory** is what a person can hold in mind for the few seconds it takes to use it. George Miller's 1956 paper gave the famous figure of seven items, plus or minus two. Later work, summarized by Nelson Cowan in 2001, puts the limit nearer four chunks once rehearsal is prevented. Either way the number is small, and it shrinks under stress, pain, or interruption, which describes a Fernhill patient well.

The principle that follows is **recognition over recall**: recognizing a thing in front of you is far easier than recalling it from memory. Three applications cover most cases.

- **Do not make a person carry information between screens.** If the confirmation screen says "Thursday 14 March, 9:40 with Dana Okafor", the patient does not have to remember what they chose two screens ago.
- **Show the options.** A list of the three practitioners is recognition. An empty field labelled "Practitioner name" is recall.
- **Chunk long strings.** A phone number displayed as 0412 555 019 is three chunks; as 0412555019 it is ten digits.

The limit is often misapplied as "menus must have at most seven items." The research is about holding items in mind with nothing on the screen. A visible menu does not have to be remembered. A long list is a scanning problem, covered next, not a memory problem.

## Choosing and reaching

Two classic results put numbers on the cost of a choice and the cost of a movement. Treat both as models with fitted constants: they predict which of two designs is faster and roughly why, not an exact time.

### Fitts's law

The time to move a pointer or a finger to a target depends on the distance to the target and its size. In the form used in human-computer interaction:

$$
T = a + b \log_2\left(\frac{D}{W} + 1\right)
$$

$T$ is the movement time, $D$ the distance to the target's center, and $W$ the target's width along the direction of travel. The constants $a$ and $b$ are fitted from measurements and depend on the device and the person. The logarithmic term is the **index of difficulty**, in bits.

Work a case. A "Confirm" button is 600 pixels from the thumb's resting position.

| Target width | $D/W + 1$ | Index of difficulty |
|---|---|---|
| 24 px | 26 | $\log_2 26 = 4.70$ bits |
| 48 px | 13.5 | $\log_2 13.5 = 3.75$ bits |

![At 600 pixels of distance, the index of difficulty falls from 4.70 bits for a 24-pixel target to 3.75 bits for a 48-pixel target.](figures/fitts.svg)

Doubling the width removes 0.95 bits. With an illustrative $b$ of 150 milliseconds per bit, that is about 140 milliseconds on every tap, and, more important on a phone, fewer misses. The law gives three practical rules: make frequent targets large, put them near where the hand already is, and remember that a target at a screen edge is effectively very wide for a mouse, because the pointer stops there.

Where it stops applying: Fitts's law describes a fast, aimed movement to a visible target. It says nothing about the time to find the target or to decide to press it. A huge button in the wrong place is still in the wrong place.

### The Hick-Hyman law

The time to choose among $n$ equally likely options grows with the logarithm of $n$:

$$
T = a + b \log_2(n + 1)
$$

Going from 4 options to 16 raises the logarithmic term from $\log_2 5 = 2.32$ to $\log_2 17 = 4.09$. Four times the options costs less than twice the decision term. That is the surprising part: when options are familiar and well organized, adding more is cheap.

The conditions carry most of the weight. The law holds when the person already knows the options and only has to select among them, as with a keypad or a familiar toolbar. It does not hold for an unfamiliar, unordered list, which must be read one item at a time, so time grows in a straight line with $n$. This is why sorting and grouping matter: an alphabetical list of 200 countries is fast, because the person can jump, and an unordered list of 20 plan features is slow.

The design conclusion is not "fewer choices." It is: remove choices the person should not have to make, order the rest by a rule they can guess, and put the common choice first as a default.

### Response time

Three thresholds, reported by Robert Miller in 1968 and popularized by Jakob Nielsen, describe how delay is perceived:

| Delay | What the person experiences | What the interface owes them |
|---|---|---|
| Up to 0.1 s | The system reacted instantly | Nothing extra |
| Up to 1 s | A noticeable pause; the train of thought survives | A sign that the action registered |
| Up to 10 s | Attention starts to leave | Progress, and a way to cancel |

These decide which loading state a design needs, which [States, Flows, and Words](../05-states-flows-and-words/README.md) takes up.

## Mental models

A **mental model** is what a person believes about how a system works. They build it from other products, from the physical world, and from whatever the interface shows them. They act on the model, not on the system. When the two disagree, the person makes an error that feels to them like the product's fault, and they are right.

Don Norman's vocabulary names the parts you control.

- A **signifier** is a perceivable cue that says what action is possible and where: an underline, a raised button, a handle. A flat gray word that happens to be tappable has no signifier.
- A **mapping** is the relationship between a control and its effect. A slider that moves right to increase is a natural mapping. Two unlabeled switches for two lights are not.
- **Feedback** tells the person what the system did with their action, soon enough to connect the two.

Norman frames failure as two gaps. The **gulf of execution** is the distance between what a person wants and the actions the interface appears to offer: "I want to move my appointment and I cannot see how." The **gulf of evaluation** is the distance between what the system did and what the person can perceive: "I tapped Reschedule; did it work?" Signifiers and mappings narrow the first gulf. Feedback narrows the second.

One consequence has its own name. **Jakob's law** observes that people spend most of their time in other products, so they expect yours to work the same way. A date picker that behaves like every other date picker costs nothing to learn. An inventive one must be so much better that it repays the learning, which is rare. Follow the convention unless you have evidence, not preference, that the convention fails your users.

### A worked diagnosis

Fernhill's old web form has a field labelled "Preferred time" and a "Submit" button. After submitting, the page reloads with the form empty. Patients phone the clinic to ask whether the booking worked, and some arrive at a time nobody confirmed.

Diagnose it with the vocabulary. The gulf of evaluation is wide: an empty form is the same picture as "nothing happened." The patient's model, from every shop and airline, is that submitting a booking form makes a booking. The system's truth is that it sent an email asking for one. Nothing on the screen signals the difference, so the model wins and the patient turns up.

The fix follows from the diagnosis, in three parts. Name the action for what it does ("Request this time"). Replace the reload with a visible result that repeats the request back ("We have your request for Thursday morning. We will text you a confirmed time by 5 pm."). And state the status in the system's own terms, requested and not confirmed. A full redesign is not required to close this gap.

## Where this leads

The grouping principles become spacing rules in [Layout, Type, and Color](../04-layout-type-and-color/README.md). Feedback and response time become states in [States, Flows, and Words](../05-states-flows-and-words/README.md). Target size returns as a requirement in [Accessibility](../06-accessibility/README.md). Mental models are what the interviews in [Research and Problem Framing](../03-research-and-problem-framing/README.md) uncover.

### Further reading

- Jon Yablonski, [Laws of UX](https://lawsofux.com/) (free).
- Don Norman, [*The Design of Everyday Things*](https://jnd.org/books/the-design-of-everyday-things-revised-and-expanded-edition/), chapters 1 to 3 (commercial book).
- Jakob Nielsen, [Response Times: The 3 Important Limits](https://www.nngroup.com/articles/response-times-3-important-limits/) (free).
- Nelson Cowan, [The magical number 4 in short-term memory](https://doi.org/10.1017/S0140525X01003922), *Behavioral and Brain Sciences*, 2001.

## Exercise

**Scenario.** Take a screenshot of any booking or checkout screen you have used on a phone. It stands in for Fernhill's competitors.

Add `audit.md` to the design file:

1. **Grouping.** Mark each visual group on the screenshot and name the principle that forms it. Find one place where spacing implies a group that the content does not have.
2. **Hierarchy.** Blur the screenshot. List the three shapes that survive, in order. State whether the first one is the primary action.
3. **Reach.** Measure the primary action's width and its distance from the bottom center of the screen. Compute its index of difficulty, then recompute it for a design with twice the width.
4. **Model.** Write one sentence stating what a first-time user would believe the primary button does, and one stating what it does. Name the gulf if they differ.

### Done when

- Every observation names a principle and the evidence on the screenshot.
- The index of difficulty is computed for both widths, with the arithmetic shown.
- At least one finding is written as a prediction that a test with real people could contradict.

## Key terms

- **Gestalt principles**: the rules by which vision groups shapes before reading them, including proximity, similarity, common region, continuity, and figure and ground.
- **Visual hierarchy**: the order in which elements on a screen win attention, set by size, contrast, weight, color, position, and motion.
- **Preattentive attribute**: a visual property such as color, size, or motion that is detected across the whole view at once, without deliberate search, as long as it is rare.
- **Working memory**: the small amount of information, about four chunks, that a person can hold in mind for a few seconds while using it.
- **Recognition over recall**: the principle that choosing from visible options is easier than retrieving the same information from memory.
- **Fitts's law**: a model in which the time to reach a target grows with the logarithm of distance divided by target width.
- **Hick-Hyman law**: a model in which the time to choose among familiar, equally likely options grows with the logarithm of the number of options.
- **Mental model**: what a person believes about how a system works; the basis on which they act and predict.
- **Signifier**: a perceivable cue that shows what action is possible and where to perform it.
- **Gulf of execution / gulf of evaluation**: the gap between what a person wants and the actions the interface appears to offer, and the gap between what the system did and what the person can perceive.
- **Jakob's law**: the observation that people spend most of their time in other products and expect a new product to work the same way.

## Summary

- Vision groups before it reads. Proximity is the strongest grouping tool and the cheapest.
- Attention goes to what differs. An attribute signals importance only while it is rare.
- Working memory holds about four chunks. Show information and options instead of asking people to remember them.
- Fitts's law rewards large, near targets. The Hick-Hyman law makes familiar, ordered choices cheap and unfamiliar lists expensive.
- People act on their mental model. Signifiers and mappings close the gulf of execution; feedback closes the gulf of evaluation.

## Review questions

1. In a form, each label is the same distance from the field above it as from the field below it. Which principle is violated, and what is the smallest fix?
   <details><summary>Answer</summary>Proximity. Equal spacing gives the eye no way to tell which field a label belongs to. Reduce the space between each label and its own field and increase the space above the label, so each label and field read as a pair. No lines or boxes are needed.</details>
2. A dashboard highlights eleven numbers in red. Why does the red no longer work, and what would restore it?
   <details><summary>Answer</summary>Red is a preattentive attribute only while it is rare. With eleven red items the eye has to search among them, which is the cost the color was meant to remove. Restore it by reserving red for one meaning, for example a value past its limit, and letting the other ten return to the normal text color.</details>
3. A target is 400 px away. Compute the index of difficulty at widths of 20 px and 44 px.
   <details><summary>Answer</summary>At 20 px: log2(400/20 + 1) = log2(21) = 4.39 bits. At 44 px: log2(400/44 + 1) = log2(10.09) = 3.33 bits. The wider target removes about 1.06 bits of difficulty, so it is faster to hit and easier to hit accurately.</details>
4. A colleague cites the Hick-Hyman law to cut a list of 30 countries down to the 8 most common. When is that the wrong conclusion?
   <details><summary>Answer</summary>When the list is ordered by a rule the person knows, such as alphabetical order. They do not compare 30 options; they jump to the right letter. The law's logarithmic growth, or the linear scan of an unordered list, does not describe that behavior. Cutting the list would make the other 22 countries impossible to choose. A better change is to keep the full alphabetical list and offer the likely choice first as a default.</details>
5. After a patient taps "Cancel appointment", the screen returns to the appointment list with no other change for two seconds. Name the gulf and give two repairs.
   <details><summary>Answer</summary>The gulf of evaluation: the system acted, or is acting, and the person cannot perceive it. Repairs: show immediate feedback on the tapped item (a "Cancelling" state within 0.1 seconds), and then a visible result, such as the item marked as cancelled with an undo option, so the person can see what changed and reverse it.</details>
