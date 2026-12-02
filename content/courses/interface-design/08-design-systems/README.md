# Design Systems

One careful designer can keep one screen consistent. Nobody can keep four hundred screens consistent by being careful, especially when thirty people and several code-generating tools are adding to them every week. At that scale, consistency has to be a property of the materials: if the only button available is the correct button, every screen that uses it is correct, including the ones nobody reviewed.

A design system is that set of materials. This chapter builds one from the bottom: the values, the names for the values, the components made from them, and the documentation that tells people which to use. It is the point in the book where design decisions become code, and where the work of a senior designer starts to affect screens they never see.

> **Learning objectives**
> - Describe the layers of a design system and what each one standardizes.
> - Structure design tokens in three tiers and store them in the Design Tokens format.
> - Design a component's API: its props, variants, states, and what it refuses to allow.
> - Decide when a pattern should become a component, and when it should not.

## Before you begin

You should have the token sheet from [Layout, Type, and Color](../04-layout-type-and-color/README.md#exercise) and be able to read CSS and a React component. The primary reference is [*Atomic Design*](https://atomicdesign.bradfrost.com/) by Brad Frost (free online). The token format follows the [Design Tokens Format Module 2025.10](https://www.designtokens.org/tr/2025.10/format/), the first stable version of the specification, published by the W3C Design Tokens Community Group on October 28, 2025.

## What a design system is

A **design system** is the shared, maintained set of decisions and parts from which a product's interface is built. It has four layers, and each standardizes something different.

| Layer | Contains | Standardizes |
|---|---|---|
| **Tokens** | Named values: colors, distances, type sizes, radii, durations | What values are allowed |
| **Components** | Coded, tested parts: button, field, dialog, card | How a control looks and behaves in every state |
| **Patterns** | Arrangements of components for a recurring task: a form, an empty state, a confirmation | How a task is solved |
| **Guidance** | Written rules, examples, and counterexamples | When to use which, and why |

Two things a design system is not. It is not a library of drawings in a design tool; drawings cannot be imported into a product, so the product drifts away from them. And it is not a project with an end date. It is a product whose users are the people building screens, and it needs the same care as any product: research into what they need, releases, documentation, and support.

The return on the investment comes from a simple asymmetry. A defect fixed in a component is fixed everywhere the component is used. A defect fixed on a screen is fixed once.

## Tokens in three tiers

A token sheet that maps names straight to values (`teal-700 = #0f766e`) is a start, and it breaks the first time you add a dark theme, because `teal-700` is the wrong color for a link on a dark surface ([the reasoning check in Chapter 4](../04-layout-type-and-color/README.md#reasoning-check)). The standard remedy is three tiers, each referring to the one below.

```text
Primitive                Semantic                 Component
(what exists)            (what it is for)         (where it is used)

color.teal.700  <------  color.accent  <--------  button.primary.background
color.teal.300  <--+
color.slate.900 <--|--   color.text.primary
                   |
                   +---  color.accent (dark theme)
```

![button.primary.background points at color.accent, which points at color.teal.700 in the light theme and color.teal.300 in the dark theme; color.text.primary points at color.slate.900.](diagrams/token-tiers.svg)

- A **primitive token** names a raw value with no meaning attached: `color.teal.700`, `space.4`. Primitives are the full palette and scale. Screens never use them directly.
- A **semantic token** names a purpose and points at a primitive: `color.accent`, `color.text.secondary`, `space.inset.card`. This is the tier that designs and components use, and the tier a theme changes.
- A **component token** names one decision in one component and points at a semantic token: `button.primary.background`. Add this tier only when a component needs to vary on its own. Many systems never need more than a few.

A theme is then a second set of values for the semantic tier. In the dark theme, `color.accent` points at `color.teal.300`, and every component that uses `color.accent` follows without a change.

Naming is the hard part and it is worth the effort. A good semantic name states the role and survives a redesign: `color.text.secondary` is still true when the gray changes. A bad one states the appearance: `color.light-gray` becomes a lie in the dark theme, where it is dark.

### The file format

Tokens belong in one file that both design tools and code read, so that neither drifts from the other. The Design Tokens format is JSON in which a token is an object with a `$value`, and a `$type` that it may inherit from its group. An alias refers to another token by its path in curly braces.

```json
{
  "color": {
    "$type": "color",
    "teal": {
      "700": {
        "$value": { "colorSpace": "srgb", "components": [0.059, 0.463, 0.431], "hex": "#0f766e" }
      },
      "300": {
        "$value": { "colorSpace": "srgb", "components": [0.369, 0.918, 0.831], "hex": "#5eead4" }
      }
    },
    "accent": {
      "$value": "{color.teal.700}",
      "$description": "The primary action and links. Use only on things a person can act on."
    }
  },
  "space": {
    "$type": "dimension",
    "4": { "$value": { "value": 16, "unit": "px" } },
    "inset": {
      "card": { "$value": "{space.4}" }
    }
  }
}
```

The file is saved with the extension `.tokens.json`. A build tool such as [Style Dictionary](https://styledictionary.com/) reads it and writes the platform outputs: CSS custom properties for the web, and equivalent constants for iOS and Android.

```css
:root {
  --color-accent: #0f766e;
  --color-text-primary: #0f172a;
  --space-inset-card: 16px;
}

[data-theme="dark"] {
  --color-accent: #5eead4;
  --color-text-primary: #e2e8f0;
}
```

The generated file is an output. Nobody edits it by hand; a change is made in the token file and rebuilt. This is the same rule this library applies to its own PDFs and website pages, and for the same reason: two editable copies of one fact will disagree.

### Reasoning check

A product has a `color.danger` token used for error text, for the "Delete" button's background, and for a red "Sale" badge. Marketing asks for the badge to become orange. Predict what goes wrong and what the token structure should have been.

Changing `color.danger` to orange turns every error message and delete button orange too. Three purposes were sharing one name because they happened to share a value. The badge was never a danger; it needed its own semantic token, such as `color.promotion`, pointing at a primitive that happened to be red. The rule: a semantic token stands for one meaning. When two uses would ever need to change separately, they are two tokens, even if their values are equal today.

## Components

A **component** is a reusable, coded part with a defined appearance, behavior, and interface. Brad Frost's atomic design gives a vocabulary for how they nest: atoms (a button, a label, an input), molecules (a labelled field with its error message), organisms (a booking form), templates, and pages. The chemistry is a metaphor. The useful idea under it is that large things are composed from small tested things.

### The API is the design

A component's **API** is the set of inputs it accepts, called **props** in React. Designing that API is a design task, because it decides what every future screen can and cannot do.

```tsx
type ButtonProps = {
  /** The visual weight. One primary per screen. */
  variant?: 'primary' | 'secondary' | 'danger';
  size?: 'medium' | 'large';
  /** Shows a progress indicator and ignores presses. */
  loading?: boolean;
  disabled?: boolean;
  /** An icon before the label. Decorative; the label names the button. */
  icon?: IconName;
  children: React.ReactNode;
  onClick?: () => void;
};
```

Read what this interface does. `variant` accepts three named values, each a meaning, so a screen cannot have a purple button. There is no `color` prop, no `style` prop, and no `className` prop. Their absence is the most important design decision in the file. A component that accepts arbitrary styles is a component that will be styled arbitrarily, and the system will stop guaranteeing anything.

Guidelines that hold up across systems:

- **Name props by meaning, not appearance.** `variant="danger"`, not `color="red"`. The appearance of danger can change; its meaning does not.
- **Prefer a small set of named variants** to booleans that combine. Three booleans (`primary`, `outline`, `ghost`) allow eight combinations, of which five are nonsense. One `variant` prop allows exactly the valid ones.
- **Make the correct use the default.** `type="button"`, a 44-pixel minimum height, a visible focus ring. People should have to work to get it wrong.
- **Build the states in.** Hover, focus, active, loading, and disabled from [States, Flows, and Words](../05-states-flows-and-words/README.md#every-component-is-a-state-machine) belong to the component, so no screen can forget one.
- **Build accessibility in.** The native element, the accessible name, the keyboard behavior, and the focus management live inside the component ([Accessibility](../06-accessibility/README.md)). This is where a design system repays its cost most clearly.

### Composition over configuration

Some components hold other content: a card, a dialog, a form field. A component that tries to express every arrangement through props grows without limit: `title`, `subtitle`, `showIcon`, `footerButtonLabel`, `secondaryFooterButtonLabel`. The alternative is **composition**: the component provides structure and slots, and the caller places parts inside.

```tsx
<Card>
  <Card.Header>
    <Card.Title>9:40 Dana Okafor</Card.Title>
  </Card.Header>
  <Card.Body>Follow-up, 30 min</Card.Body>
  <Card.Actions>
    <Button variant="secondary">Reschedule</Button>
    <Button variant="danger">Cancel</Button>
  </Card.Actions>
</Card>
```

The card still controls what matters for consistency, which is padding, spacing between slots, radius, and surface color. The caller controls the content. Use configuration (props) for a closed set of choices and composition for open-ended content.

### When to make a component

Adding a component is a commitment to maintain it. Three tests help.

1. **The rule of three.** The pattern has appeared three times, in places that need to stay the same. Two occurrences may be coincidence, and abstracting too early fixes the wrong shape.
2. **It has behavior or states worth getting right once.** A dialog qualifies on its first use, because focus management is hard. A heading with a line under it may never qualify.
3. **You can name it by what it is for.** If the only name available describes how it looks ("BlueBox"), the purpose is not yet understood.

The opposite failure is as common: a component stretched to cover cases it was not made for, through a growing list of flags. When a component needs a prop that only one screen uses, that screen probably needs a different component.

## Documentation

A component nobody can find will be rebuilt. Each component's documentation needs five things:

- **What it is for**, in one sentence.
- **When to use it and when not to**, with the alternative named. "Use a dialog for a decision that must be made before continuing. For information that does not block, use an inline message."
- **Every variant and state, live**, which [Storybook](../09-storybook/README.md) provides.
- **Do and do not**, with pictures. Counterexamples teach faster than rules.
- **The props**, generated from the code so that they cannot go out of date.

Write the "when not to use it" part with care. Most misuse of a design system is a correct component in the wrong place.

## Where this leads

[Storybook](../09-storybook/README.md) is where each component and each of its states is rendered, documented, and tested in isolation. [Testing Designs](../10-testing-designs/README.md) adds the tests that stop a token change from breaking forty screens unnoticed. [Consistency at Scale](../11-consistency-at-scale/README.md) covers the people side: who may change the system, how changes are released, and how adoption is measured. For the general discipline of designing an interface that others depend on, see [Design Patterns](../../software-engineering/04-design-patterns/README.md) and [Developer Experience](../../software-engineering/14-developer-experience/README.md) in *Software Engineering*.

### Further reading

- Brad Frost, [*Atomic Design*](https://atomicdesign.bradfrost.com/) (free online).
- W3C Design Tokens Community Group, [Design Tokens Format Module 2025.10](https://www.designtokens.org/tr/2025.10/format/) (free).
- Alla Kholmatova, [*Design Systems*](https://www.smashingmagazine.com/design-systems-book/) (commercial book).
- Nathan Curtis, [Naming Tokens in Design Systems](https://nathanacurtis.substack.com/p/naming-tokens-in-design-systems-9e86c7444676) (free).

## Exercise

**Scenario.** Turn Fernhill's token sheet and screens into the start of a design system.

Add to the design file:

1. **`fernhill.tokens.json`**: your tokens in the Design Tokens format, in at least two tiers. Primitives for color, space, type size, and radius; semantic tokens for every role your screens use; a second set of semantic color values for the dark theme.
2. **`components.md`**: an inventory of every distinct component in your two Fernhill screens. For each: its purpose in one sentence, its variants, its states, and its props as a type definition. Mark which props you deliberately left out.
3. **One component in code**: build the button, or the time-slot control, in React with CSS that uses only your semantic tokens as custom properties.

### Done when

- No semantic token name describes an appearance.
- Switching the theme changes only semantic values; no component file changes.
- The coded component has no way to receive an arbitrary color or style, and it handles focus, loading, and disabled states.
- The inventory has no two components that do the same job.

## Key terms

- **Design system**: the shared, maintained set of tokens, components, patterns, and guidance from which a product's interface is built.
- **Primitive token**: a design token that names a raw value with no meaning attached, such as one step of a color palette or a spacing scale.
- **Semantic token**: a design token that names a purpose, such as accent or secondary text, and points at a primitive token; themes change this tier.
- **Component token**: a design token that names one decision inside one component and points at a semantic token.
- **Theme**: a set of values for a product's semantic tokens, such as light or dark, that changes appearance without changing components.
- **Design Tokens format**: the W3C community group's JSON file format for design tokens, in which each token has a `$value` and a `$type` and may refer to another token by its path.
- **Component API**: the set of inputs a component accepts, which decides what every screen that uses it can and cannot do.
- **Variant**: a named version of a component that carries a meaning, such as primary, secondary, or danger.
- **Composition**: building an interface by placing components inside the slots of other components, instead of adding configuration options to one large component.
- **Atomic design**: Brad Frost's model of an interface as nested levels of parts: atoms, molecules, organisms, templates, and pages.

## Summary

- At scale, consistency must come from the materials. A fix in a component reaches every screen that uses it.
- A design system has tokens, components, patterns, and guidance, and is maintained as a product.
- Use three tiers of tokens. Screens and components use semantic tokens; a theme is another set of semantic values.
- A component's API is a design. What it refuses to accept is what keeps the system consistent.
- Make a component after three uses, or when its behavior is hard to get right. Document when not to use it.

## Review questions

1. Why should components refer to `color.accent` and not to `color.teal.700`?
   <details><summary>Answer</summary><code>color.teal.700</code> is a primitive: a raw value with no purpose. If components use it, a dark theme or a rebrand means editing every component. <code>color.accent</code> is a semantic token that states a purpose. A theme changes what it points at, and every component follows without being touched.</details>
2. A button component has the props `primary`, `outline`, and `small`, all booleans. Name the problem and redesign the interface.
   <details><summary>Answer</summary>Booleans combine. <code>primary</code> and <code>outline</code> can both be true, which has no defined appearance, and each new boolean doubles the number of combinations to design and test. Replace them with enumerated props: <code>variant: 'primary' | 'secondary'</code> and <code>size: 'medium' | 'small'</code>. Only valid combinations can then be expressed.</details>
3. A teammate asks for a `className` prop on the button "for flexibility." What do you say?
   <details><summary>Answer</summary>A style escape hatch lets any screen change the button's color, padding, or focus ring, so the component stops guaranteeing consistency or accessibility. Ask what they need to achieve. If it is a real, repeated need, add a named variant that every screen can use. If it is one screen's exception, that screen may need a different component, or the design may need to change.</details>
4. A card pattern appears on two screens with slightly different content. Should it become a component now?
   <details><summary>Answer</summary>Usually not yet. Two occurrences do not show which parts are fixed and which vary, so an early abstraction tends to fix the wrong shape and then grow flags. Wait for a third use, unless the pattern has behavior or accessibility requirements that are hard to get right, in which case building it once is justified at the first use.</details>
5. Tokens are stored in a JSON file and CSS custom properties are generated from it. A developer fixes a color by editing the generated CSS. What happens next, and what is the rule?
   <details><summary>Answer</summary>The next build overwrites the edit, and the design tool that reads the token file never saw it, so design and code now disagree. Generated files are outputs. Make the change in the token file and rebuild, so that there is one source for each value.</details>
