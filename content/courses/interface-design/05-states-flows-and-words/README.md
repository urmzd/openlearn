# States, Flows, and Words

A mockup shows one moment: the data has loaded, there is a reasonable amount of it, the person has done nothing wrong, and the network is fine. A product spends much of its life in other moments. The list is empty because the patient is new. The request is still in flight. The slot was taken four seconds ago. The phone number has nine digits. Interaction design is the work of deciding what the interface does in every one of those moments, and how a person moves between them.

The quality gap between an ordinary product and a very good one is mostly here. Two teams can ship the same happy path. The better team has also designed the first-run screen, the slow connection, the error that tells you what to do, and the undo.

> **Learning objectives**
> - Enumerate the states of a component and of a screen with a state matrix, and design each one.
> - Choose feedback by response time, and decide between a spinner, a skeleton, and an optimistic update.
> - Design a form: labels, validation timing, and error messages that say what to do.
> - Draw a flow with its failure branches, and write interface text that names actions and outcomes.

## Before you begin

You should have worked through [How People See and Decide](../02-how-people-see-and-decide/README.md), for feedback, mental models, and response-time limits, and [Layout, Type, and Color](../04-layout-type-and-color/README.md). The primary reference is Jakob Nielsen's [10 Usability Heuristics for User Interface Design](https://www.nngroup.com/articles/ten-usability-heuristics/) (free). A supplement is Scott Hurff's essay on the [UI stack](https://www.scotthurff.com/posts/why-your-user-interface-is-awkward-youre-ignoring-the-ui-stack/) (free), the source of the five-state view of a screen used below.

## Every component is a state machine

A button is not one picture. It is a small machine with several states, and a person moves it between them.

| State | When | What must change |
|---|---|---|
| **Default** | Nothing is happening | The resting appearance; it must look pressable |
| **Hover** | A pointer is over it | A slight change that confirms it is interactive (pointer devices only) |
| **Focus** | It will receive keyboard input | A clearly visible outline; never removed ([Accessibility](../06-accessibility/README.md)) |
| **Active** | It is being pressed | An immediate change, within 0.1 seconds |
| **Loading** | Its action is in progress | A progress sign; a second press must not repeat the action |
| **Disabled** | The action is not available | A quieter appearance, and a visible reason nearby |

A design that draws only the default state has left five decisions to whoever writes the code. They will be made, in a hurry, and differently for each component.

The disabled state deserves particular care. A grayed-out "Confirm" button with no explanation is a dead end: the person can see that something is wrong and cannot tell what. Either say what is missing next to the button, or leave the button enabled and explain the problem when it is pressed. The second option is often better, because the explanation arrives exactly when the person asks for it.

## The five states of a screen

A screen that shows data has states as well. Scott Hurff's list is the one most teams use:

| State | The person sees | Design question |
|---|---|---|
| **Ideal** | The data, in a typical amount | The mockup everybody draws |
| **Empty** | No data yet | What is this place for, and what is the first step? |
| **Loading** | The data is coming | How long will it take, and what will appear? |
| **Partial** | One item, or five thousand, or a name sixty characters long | Does the layout survive real data? |
| **Error** | Something failed | What happened, was anything lost, and what can they do now? |

The **empty state** is the first thing every new user sees, and it is often an afterthought. An empty appointments list that says "No data" is accurate and useless. One that says "You have no upcoming appointments" with a "Book an appointment" button teaches what the screen is for and offers the next action.

The partial state is where layouts break. Test every design with the longest name in the data set, a list of one, a list of several hundred, and a missing optional field. The ideal mockup with five tidy rows proves nothing about any of these.

### The state matrix

Combine the two ideas into a table: rows are the components or regions of a screen, columns are the states. Each cell is either a design or the words "cannot occur", with a reason.

| Region | Ideal | Empty | Loading | Partial | Error |
|---|---|---|---|---|---|
| Slot list | Days with time buttons | "No times this week" and a button to the next week with times | Skeleton of three days | One slot only; forty slots | "We could not load times" and Retry |
| Practitioner picker | Three names | Cannot occur: a clinic always has one | With the slot list | A long name wraps to two lines | With the slot list |
| Continue button | Enabled after a time is chosen | Hidden | Disabled | As ideal | As ideal |

A **state matrix** is the cheapest tool in this book. It takes twenty minutes, it finds the missing designs before an engineer does, and it is exactly what [Storybook](../09-storybook/README.md) will later hold as code: one story per cell.

## Feedback and waiting

Every action needs an answer, and the response-time limits from [How People See and Decide](../02-how-people-see-and-decide/README.md#response-time) tell you which kind.

| Expected wait | Feedback |
|---|---|
| Under 0.1 s | The result itself |
| 0.1 s to 1 s | A state change on the control that was pressed; no spinner, which would only flash |
| 1 s to 10 s | A loading indicator: a **skeleton screen** when you know the shape of what is coming, a spinner when you do not |
| Over 10 s | A progress bar with real progress, a way to cancel, and permission to leave and come back |

A skeleton screen draws gray placeholder shapes where the content will be. It works because the layout does not jump when the data arrives, and because the person can already see where to look.

An **optimistic update** removes the wait entirely. The interface shows the result at once, as if the request had already succeeded, and sends the request in the background. If it fails, the interface restores the previous state and says so. This suits actions that almost always succeed and are easy to reverse, such as marking a patient as arrived. It is wrong for actions where a false success does harm. Confirming a booking is one: a patient who saw "Booked" and closed the page will not see the later correction, and will arrive for a slot they do not hold.

### Reasoning check

A patient taps a time, and the slot is confirmed by the server in about 800 milliseconds. Between the tap and the response, another patient could take the same slot. Predict which feedback pattern fits, and what the failure state must contain.

Not optimistic, for the reason above. The wait is under a second, so the pressed button changes to a "Booking" state at once and a second tap is ignored. The failure state must do three things: say what happened in plain words ("That time was just taken"), keep everything the patient already chose, and offer the nearest alternatives on the same screen. Sending the patient back to the start with an error banner would discard their work for a failure that was not their fault.

## Preventing and recovering from errors

Errors come in two kinds, and they have different remedies. A **slip** is the right intention carried out wrongly: a mistyped digit, a tap on the neighboring button. A **mistake** is the wrong intention: the person misunderstood what the action does. Slips are prevented by constraints and recovered with undo. Mistakes are prevented by clearer signifiers and words ([mental models](../02-how-people-see-and-decide/README.md#mental-models)).

In order of preference:

1. **Make the error impossible.** Do not offer times that are already taken. Offer a date picker that cannot select a past date.
2. **Make it reversible.** Prefer **undo** to a confirmation dialog. "Appointment cancelled. Undo" lets the common case proceed without interruption and still rescues the slip. Confirmation dialogs are answered by reflex after the third time a person sees one.
3. **Confirm only what cannot be undone**, and name the consequence in the button: "Delete patient record", never "OK".
4. **Explain, when it happens anyway.**

An error message has three jobs: say what happened, say whether anything was lost, and say what to do next. Compare:

| Weak | Better |
|---|---|
| Invalid input | Enter a mobile number with 10 digits, for example 0412 555 019 |
| Error 409 | That time was just taken. Here are the nearest free times. |
| Something went wrong | We could not save your booking because the connection dropped. Your details are still here. Try again. |

The weak messages describe the system. The better ones are addressed to the person and end in an action. None of them blames the person or uses the word "invalid".

## Forms

Forms are where a product asks for effort, and they repay care more than any other pattern.

**Ask for less.** Every field is a cost. For each one, ask what happens if it is removed. Fernhill's booking needs a name, a mobile number, and a time. A date of birth, an address, and a referral number can wait until the visit, or may never be needed.

**Label every field, visibly, above the field.** A placeholder inside the field is not a label: it disappears when the person starts typing, which is the moment they need it, and it is usually too faint to read. Labels above fields also survive narrow screens and long translations.

**Validate at the right moment.** There are three choices, and the common wrong one is the first:

| When | Effect |
|---|---|
| On every keystroke | The field shows an error while the person is still typing a correct answer |
| When the person leaves the field | The error appears as soon as the answer is complete; the usual best choice |
| On submit | All errors at once; acceptable for short forms, and always needed as a final check |

Once a field has shown an error, re-check it on every keystroke so that the error disappears the moment it is fixed.

**Put the error next to the field**, in text, with an icon, and in the danger color. Keep what the person typed. On submit with errors, move focus to the first field that failed.

**Use the right input.** A phone-number field that brings up a numeric keypad, a one-time-code field that the phone can fill in, and autocomplete attributes that let the browser supply a name and address each remove typing that a patient with one free thumb will be grateful not to do.

## Flows

A **user flow** is the path a person takes through screens to reach a goal, including the branches where something goes wrong. Draw it before you draw screens. A flow drawn as boxes and arrows costs minutes and exposes missing screens and dead ends while they are still free to fix.

Here is Fernhill's rescheduling flow, entered from the reminder text message:

```text
Reminder text  -->  Appointment details  -->  Choose new time  -->  Confirm change  -->  Done
   (link)            |          |                 |      |               |
                     |          |                 |      |               +-- slot taken --> back to Choose new time,
                     |          |                 |      |                                   choices kept
                     |          |                 |      +-- no times this week --> next week with times
                     |          |                 +-- back --> Appointment details, nothing changed
                     |          +-- Cancel appointment --> "Cancelled. Undo" --> Done
                     +-- link expired --> "This appointment has passed" + Book a new one
```

![The rescheduling flow from the reminder text to Done, with branches for an expired link, a cancel with undo, going back, no times this week, and a slot taken while confirming.](diagrams/reschedule-flow.svg)

Four checks apply to any flow.

1. **Every screen has a way forward and a way back**, and going back loses nothing.
2. **Every failure branch ends somewhere useful**, not at a generic error page.
3. **The person never has to identify themselves twice.** The link in the text message already knows which appointment it is.
4. **Count the steps on the main path** and question each one. The flow above reaches a new time in three taps.

For the notation of larger diagrams, [Diagramming](../../software-engineering/11-diagramming/README.md) in *Software Engineering* covers the conventions.

## Words are interface

Most of what a person uses to understand a screen is text. **Microcopy** is the small text of an interface: labels, button text, hints, errors, and confirmations. Five rules cover most cases.

- **Name a button for what it does.** "Book this time", "Cancel appointment", "Send code". "Submit", "OK", and "Yes" force the person to reread the question.
- **Use the person's words.** If patients say "appointment", do not write "session", "consultation", and "booking" for the same thing on three screens. One name for one thing.
- **Say the specific thing.** "Thursday 14 March, 9:40 am" beats "your selected slot".
- **Put the important words first.** People read the first two words of a line and skip the rest.
- **Cut.** Remove any sentence that the person can act without. Welcome messages, instructions that restate the label, and reassurance that nothing asked for are the usual candidates.

A link's text should make sense on its own: "Read the cancellation policy", not "Click here". People who navigate with a screen reader often move through the links alone, and a list of six "Learn more" links tells them nothing.

## Motion

Motion can explain a change: where a panel came from, which item was removed, that a tap registered. Keep such transitions short, on the order of 100 to 300 milliseconds, so that they inform without making anyone wait. Motion that does not explain a change is decoration, and it competes with the task.

Some people experience dizziness or nausea from large movement on a screen. Operating systems offer a "reduce motion" setting, and an interface must honor it by replacing movement with a fade or with nothing ([Accessibility](../06-accessibility/README.md)).

## Where this leads

Every cell of a state matrix becomes a story in [Storybook](../09-storybook/README.md) and a case in [Testing Designs](../10-testing-designs/README.md). Focus, labels, and error identification are stated as requirements in [Accessibility](../06-accessibility/README.md). The states and edge cases form most of the handoff specification in [The Design Process](../07-the-design-process/README.md).

### Further reading

- Jakob Nielsen, [10 Usability Heuristics for User Interface Design](https://www.nngroup.com/articles/ten-usability-heuristics/) (free).
- Scott Hurff, [How to fix a bad user interface](https://www.scotthurff.com/posts/why-your-user-interface-is-awkward-youre-ignoring-the-ui-stack/) (free).
- Adam Silver, [*Form Design Patterns*](https://www.smashingmagazine.com/2018/10/form-design-patterns-release/) (commercial book).
- GOV.UK Design System, [Error message](https://design-system.service.gov.uk/components/error-message/) (free; a tested standard for wording errors).

## Exercise

**Scenario.** Extend your Fernhill screens from [Layout, Type, and Color](../04-layout-type-and-color/README.md#exercise) from one moment to all of them.

Add three documents to the design file:

1. **`states.md`**: a state matrix for the patient's slot-selection screen and for the receptionist's schedule. Every cell holds a sketch, a sentence, or "cannot occur" with the reason.
2. **`flows.md`**: flows for booking and for rescheduling from a reminder, each with at least three failure branches.
3. **`copy.md`**: the exact text of every button, label, empty state, and error message in both flows.

### Done when

- No cell in the state matrix is blank.
- Every failure branch ends on a screen that keeps the person's earlier choices and offers a next action.
- Every button is named with a verb and its object, and no error message contains "invalid", "error", or a code.
- The booking form asks for nothing that the first visit could collect instead.

## Key terms

- **State matrix**: a table with the regions or components of a screen as rows and their possible states as columns, in which every cell holds a design or a reason it cannot occur.
- **Empty state**: what a screen shows when it has no data yet; it should explain what the screen is for and offer the first action.
- **Skeleton screen**: a loading state that draws placeholder shapes in the layout of the content that is about to appear.
- **Optimistic update**: showing the result of an action immediately, before the server confirms it, and reverting with an explanation if the request fails.
- **Slip / mistake**: a slip is a correct intention carried out wrongly; a mistake is an incorrect intention caused by misunderstanding the system.
- **Undo**: a control that reverses a completed action, used in place of a confirmation dialog so that the common case is not interrupted.
- **User flow**: a diagram of the screens and decisions a person passes through to reach a goal, including the branches taken when something fails.
- **Microcopy**: the small text of an interface, such as labels, button text, hints, error messages, and confirmations.

## Summary

- A mockup is one moment. Design every state of every component and screen, and record them in a state matrix.
- Choose feedback by the length of the wait. Use optimistic updates only where a false success is harmless.
- Prevent errors first, make them reversible second, and explain them in terms of what the person should do.
- Forms: fewer fields, visible labels above fields, validation when the person leaves a field, errors beside the field.
- Draw the flow with its failure branches before the screens, and name every action in the person's words.

## Review questions

1. A design review shows a polished appointments list with six rows. Name four states of that screen that the review has not shown.
   <details><summary>Answer</summary>Empty (a new patient with no appointments), loading (the list has not arrived), partial (one row, several hundred rows, or a very long practitioner name), and error (the list failed to load). Each needs a design, and the empty state is the first thing a new patient sees.</details>
2. When is an optimistic update the wrong choice? Give an example from a clinic.
   <details><summary>Answer</summary>When a false success causes harm or is hard to correct. Confirming a booking is the example: if the interface shows "Booked" and the server later rejects it because the slot was taken, a patient who has closed the page will arrive for a slot they do not hold. Wait for the server and show a "Booking" state on the button instead.</details>
3. Rewrite the error message "Invalid date" for a field where a patient entered a date in the past.
   <details><summary>Answer</summary>"Choose a date from today onwards." It says what to do instead of describing the fault. Better still, prevent the error: use a date picker in which past dates cannot be selected, so the message is never needed.</details>
4. Why is undo usually better than a confirmation dialog for cancelling an appointment?
   <details><summary>Answer</summary>A confirmation interrupts every cancellation, including the large majority that are intended, and people learn to dismiss it without reading. Undo lets the action complete at once and still recovers the slip, because the person sees the result and can reverse it. Keep confirmation for actions that cannot be reversed.</details>
5. A sign-up form validates the email field on every keystroke and shows "Invalid email" after the first letter. What is the better timing?
   <details><summary>Answer</summary>Validate when the person leaves the field, so the check runs on a finished answer. After an error has been shown, re-check on each keystroke so that the message disappears as soon as the address is corrected. Run a final check on submit.</details>
