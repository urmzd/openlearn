# Layout, Type, and Color

Visual design has a reputation as the part of the craft that cannot be taught, the part you either have an eye for or do not. Most of that reputation comes from watching experienced designers make fast choices without explaining them. Slow the choices down and they turn out to be a small number of constraints applied consistently: spacing drawn from a short scale, text set in a few sizes, color assigned by role and checked by a formula.

This chapter gives you those constraints. The claim behind it is that a restricted set of values, chosen once, produces better screens than free choice, because consistency is itself what the eye reads as quality. You will set up a spacing scale, a type scale, and a color palette with roles, and you will compute a contrast ratio by hand so that the number is never a mystery again.

> **Learning objectives**
> - Build a spacing scale and use it to express grouping, so that space carries structure.
> - Set a type scale with a ratio, and choose size, line height, and line length for readable text.
> - Assign colors by role, and compute a contrast ratio from two hex values.
> - Record the values as design tokens with names that state purpose.

## Before you begin

You should have worked through [How People See and Decide](../02-how-people-see-and-decide/README.md); this chapter turns its grouping and hierarchy principles into values. The primary reference is [*Practical Typography*](https://practicaltypography.com/) by Matthew Butterick (free to read online). A supplement is [*Refactoring UI*](https://www.refactoringui.com/) by Adam Wathan and Steve Schoger (commercial book), the most practical single source on visual design for people who build.

## Constraint before taste

Open any stylesheet that grew without rules and count the distinct values. A typical result is fourteen font sizes, twenty-two margins between 3 and 40 pixels, and nine grays. No one chose that. Each value was reasonable at the moment it was typed. The screen it produces looks slightly wrong everywhere, because two elements that should match differ by 2 pixels, and the eye notices misalignment far more readily than it notices alignment.

The fix is to decide the allowed values before designing, and then choose only from them. A set of named, allowed values is a set of **design tokens**. This chapter defines the first tokens; [Design Systems](../08-design-systems/README.md) shows how to store and distribute them.

Fewer options also makes design faster. Choosing between 16 and 24 pixels takes a glance. Choosing among every integer from 12 to 30 takes a debate.

## Space

### A spacing scale

A **spacing scale** is a short list of distances used for every margin, padding, and gap. A common base is 4 pixels, with steps that grow as they get larger, because the eye judges space by ratio: 4 and 8 look different, while 44 and 48 look the same.

| Token | Value | Typical use |
|---|---|---|
| `space-1` | 4 px | Between an icon and its label |
| `space-2` | 8 px | Between a label and its field |
| `space-3` | 12 px | Padding inside a compact control |
| `space-4` | 16 px | Padding inside a card; between related items |
| `space-6` | 24 px | Between groups |
| `space-8` | 32 px | Between sections |
| `space-12` | 48 px | Between major regions of a page |

![The seven spacing tokens drawn to scale: 4, 8, 12, 16, 24, 32 and 48 pixels.](figures/spacing-scale.svg)

The names carry the multiple of the base, so `space-6` is six times 4 pixels. Seven values are enough for most products.

### Space carries structure

Proximity says that closer things belong together. That gives a rule you can apply mechanically: **the space inside a group must be smaller than the space around it**, at every level of nesting.

Take one appointment card from Fernhill's schedule:

```text
+--------------------------------------------+   card padding: 16
|  9:40                                      |
|  (4)                                       |   time to name: 4
|  Dana Okafor                               |
|  (12)                                      |   name block to detail: 12
|  Follow-up, 30 min                         |
|  (16)                                      |   detail to actions: 16
|  [ Reschedule ]   [ Cancel ]               |   between buttons: 8
+--------------------------------------------+
        (24 between cards)
```

Read the distances from the inside out: 4, 8, 12, 16, then 24 between cards. Each level of grouping uses a larger step than the level inside it, so the structure is visible with no lines at all. Now imagine the gap between cards reduced to 12 pixels. It would be smaller than the card's own padding, the cards would seem to merge, and you would reach for a heavier border to separate them again. The need for a border was created by a spacing mistake.

![Two appointment cards drawn to scale: 4 pixels from time to name, 12 to the detail, 16 to the buttons, 8 between buttons, 16 of padding and 24 between cards.](figures/card-spacing.svg)

### Alignment and the grid

Every element should share an edge with something else. An element whose left edge matches nothing looks misplaced even when a viewer cannot say why. In practice this means few alignment lines: for a phone screen, one left margin that text, fields, and cards all start from.

A **grid** is a set of columns that elements span, used so that alignment lines repeat across pages. Twelve columns is conventional on wide screens because twelve divides by two, three, four, and six. On a phone the grid usually collapses to one column with a 16-pixel margin. Do not start from the grid. Start from the content and its reading order at the narrowest width, then let it spread across columns as space allows.

Line length is a layout decision with a known range. Body text reads comfortably at roughly 45 to 75 characters a line. A paragraph that stretches the full width of a desktop monitor is harder to read, so cap the width of the text column, not the page.

## Type

Most of an interface is text, so most of visual design is typography. Three decisions cover the majority of it.

### A type scale

A **type scale** is the short list of font sizes a product uses. Generate it from a base size and a ratio, then round to whole pixels. With a base of 16 pixels and a ratio of 1.25:

| Step | Calculation | Rounded | Role |
|---|---|---|---|
| -1 | 16 / 1.25 = 12.8 | 13 px | Captions, secondary detail |
| 0 | 16 | 16 px | Body text |
| +1 | 16 × 1.25 = 20 | 20 px | Card titles, subheadings |
| +2 | 16 × 1.25² = 25 | 25 px | Page titles on a phone |
| +3 | 16 × 1.25³ = 31.25 | 31 px | Page titles on a desktop |

![The type scale drawn at size: 31, 25, 20, 16 and 13 pixels, from desktop page title to caption.](figures/type-scale.svg)

A ratio keeps adjacent sizes clearly different. Sizes of 16, 17, and 18 pixels on one screen read as a mistake, not as hierarchy. Most product interfaces need four or five sizes. A dense tool for expert users, such as Fernhill's desktop schedule, may use a smaller ratio such as 1.2 and a 14-pixel body.

### Hierarchy without size

Size is one of three levers for ranking text, and the one that costs the most layout space. The other two are **weight** (regular against semibold) and **color** (primary text against a quieter secondary gray). A reliable pattern uses two weights and two or three text colors:

| Role | Size | Weight | Color |
|---|---|---|---|
| The fact the person came for | 20 px | Semibold | Primary |
| Body | 16 px | Regular | Primary |
| Supporting detail | 16 px | Regular | Secondary |
| Labels, metadata | 13 px | Regular | Secondary |

De-emphasizing the supporting text is often more effective than enlarging the important text. A common error is to make a label ("Appointment time:") as strong as its value ("9:40"). The value is what the person came for. Quiet the label, or remove it when the value explains itself.

### Line height and line length

**Line height** is the distance from one baseline to the next, given as a multiple of the font size. Body text needs about 1.5. Large headings need less, about 1.1 to 1.25, because the same multiple at 31 pixels opens a visibly loose gap. Long lines need a little more line height, and short lines a little less, because the eye has to travel back further to find the next line.

Use one typeface family for the interface unless a brand requires two. Check in the browser that it actually loaded: a missing font falls back without an error, and the page then renders in a typeface nobody chose.

## Color

### Roles, not hues

Beginners pick colors. Experienced designers pick **roles** and then assign a color to each. A role is a job a color does on the screen.

| Role | Job | Fernhill, light theme |
|---|---|---|
| `surface` | The page background | `#ffffff` |
| `surface-raised` | Cards and panels | `#f1f5f9` |
| `text-primary` | Text the person reads | `#0f172a` |
| `text-secondary` | Supporting text | `#64748b` |
| `border` | Dividers and field outlines | `#cbd5e1` |
| `accent` | The primary action and links | `#0f766e` |
| `danger` | Destructive actions and errors | `#b91c1c` |

Most of a good interface is neutral: backgrounds, text, and borders in a family of grays. The **accent color** is used sparingly, and that is what makes it work, by the rarity argument in [How People See and Decide](../02-how-people-see-and-decide/README.md#hierarchy-and-attention). A rough working proportion is that the accent covers a few percent of the screen. If everything is teal, nothing is the primary action.

Give each color one meaning. If teal means "you can tap this", do not also use teal for decorative headings. If red means "destructive or wrong", do not use it for a sale badge.

Never let color be the only carrier of a meaning. About one man in twelve has some form of color vision deficiency, and a red or green dot is ambiguous to many of them. Pair color with text, an icon, or position ([Accessibility](../06-accessibility/README.md)).

### Contrast, computed

Text must differ enough in lightness from its background to be read by people with reduced vision, on a phone in sunlight, by anyone who is tired. The Web Content Accessibility Guidelines (WCAG) define a **contrast ratio** between two colors and set minimums: 4.5 to 1 for body text, and 3 to 1 for large text and for the visible parts of controls.

The ratio is computed from **relative luminance**, a measure of how light a color appears, from 0 for black to 1 for white.

Step 1. Convert each channel of the color from 0 to 255 into 0 to 1, then linearize it:

$$
c_{\text{lin}} = \begin{cases} c / 12.92 & \text{if } c \le 0.04045 \\ \left( \dfrac{c + 0.055}{1.055} \right)^{2.4} & \text{otherwise} \end{cases}
$$

Step 2. Weight the three channels by how sensitive the eye is to each:

$$
L = 0.2126\,R_{\text{lin}} + 0.7152\,G_{\text{lin}} + 0.0722\,B_{\text{lin}}
$$

Step 3. Divide the lighter luminance by the darker, with a small constant added to each:

$$
\text{ratio} = \frac{L_{\text{lighter}} + 0.05}{L_{\text{darker}} + 0.05}
$$

Work it for the gray `#767676` on white. Each channel is hexadecimal 76, which is 118, and $118 / 255 = 0.4627$. Linearized: $((0.4627 + 0.055) / 1.055)^{2.4} = 0.1812$. All three channels are equal, so $L = 0.1812$. White has $L = 1$. The ratio is $(1 + 0.05) / (0.1812 + 0.05) = 4.54$. This gray passes 4.5 to 1 with almost nothing to spare, which makes it a useful reference point: any gray lighter than `#767676` fails for body text on white.

![Contrast ratio of gray text on white falls from 21 for black to 1 for white and crosses 4.5 at #767676, which gives 4.54; every lighter gray fails for body text.](figures/contrast-gray.svg)

The green weight, 0.7152, explains a frequent surprise. Pure green and pure yellow are far lighter than they seem, so white text on a bright green button usually fails.

Check every text and background pair in the palette, not only the obvious one:

| Pair | Ratio | Body text (4.5) |
|---|---|---|
| `text-primary` `#0f172a` on `surface` | 17.85 | Pass |
| `text-secondary` `#64748b` on `surface` | 4.76 | Pass |
| A lighter gray `#94a3b8` on `surface` | 2.56 | Fail |
| White on `accent` `#0f766e` | 5.47 | Pass |
| White on `danger` `#b91c1c` | 6.47 | Pass |

![The palette pairs against the 4.5 line: 17.85, 4.76, 5.47 and 6.47 pass, and #94a3b8 on the surface fails at 2.56.](figures/contrast-pairs.svg)

The third row is the mistake to learn from. `#94a3b8` is a pleasant, quiet gray, and it is the color many designs use for placeholder text and captions. It fails by a wide margin. "Quiet" text still has to be readable.

### Reasoning check

Fernhill wants a dark theme. Predict what happens if you keep the same accent, `#0f766e`, for links on a dark surface of `#0f172a`.

It fails. The ratio is 3.26 to 1, below 4.5. A color that is dark enough to carry white text is too dark to be text on a dark background. A dark theme needs its own value for the same role: a light teal such as `#5eead4` gives 12.07 to 1 on that surface. This is the practical reason to name tokens by role. `accent` can hold one value in the light theme and another in the dark theme, and nothing that uses `accent` has to change.

## Putting it on one screen

Apply the three systems to the patient's slot-selection screen, in order.

1. **Rank the content.** First: the available times. Second: the day and practitioner they belong to. Third: everything else.
2. **Lay it out in one column** with a 16-pixel margin. Day heading, then a set of time buttons, then the next day.
3. **Space it by grouping.** 8 pixels between time buttons in a day, 12 between a day heading and its buttons, 32 between days.
4. **Set the type.** Day headings at 20 pixels semibold. Times at 16 pixels inside buttons at least 44 pixels tall, for reach. The practitioner's name once at the top, not on every row.
5. **Color it last.** Everything neutral. The selected time takes the accent as a fill. The single "Continue" button takes the accent. Nothing else does.

![The slot-selection screen drawn to scale: a 16-pixel margin, 12 pixels from day heading to buttons, 8 between 44-pixel time buttons, 32 between days, and the accent only on the chosen time and Continue.](figures/slot-screen.svg)

Step 5 comes last on purpose. A layout that works in gray has a sound hierarchy. A layout that needs color to be understood is hiding a structural problem.

## Where this leads

Tokens defined here are stored in a standard file format and turned into code in [Design Systems](../08-design-systems/README.md). The contrast and target-size requirements are stated in full in [Accessibility](../06-accessibility/README.md). [Consistency at Scale](../11-consistency-at-scale/README.md) shows how to stop a fifteenth font size from entering the codebase.

### Further reading

- Matthew Butterick, [*Practical Typography*](https://practicaltypography.com/), especially "Typography in ten minutes" (free online).
- Adam Wathan and Steve Schoger, [*Refactoring UI*](https://www.refactoringui.com/) (commercial book).
- W3C, [Understanding Success Criterion 1.4.3: Contrast (Minimum)](https://www.w3.org/WAI/WCAG22/Understanding/contrast-minimum.html) (free).

## Exercise

**Scenario.** Design the patient's slot-selection screen and one appointment card for the receptionist's schedule, using the [design brief](../03-research-and-problem-framing/README.md#exercise) from Chapter 3.

Add two documents to the design file:

1. **`tokens-v1.md`**: a spacing scale, a type scale with its base and ratio, and a color table of roles with a light value and a dark value for each. Include the contrast ratio of every text and background pair you intend to use, computed by hand for at least one pair and with a tool for the rest.
2. **`screens-v1`**: the two designs, drawn in any tool or on paper, first in gray only and then with color. Annotate each distance with its spacing token.

### Done when

- Every distance and font size on the screens is a token from `tokens-v1.md`; no other value appears.
- The gray version passes the squint test: the available times are the strongest shapes.
- Every text pair meets 4.5 to 1, or 3 to 1 if the text is at least 24 pixels, in both themes.
- The accent color appears only on things the person can act on.

## Key terms

- **Design token**: a named, allowed value for a visual property such as a color, a distance, or a font size, chosen once and reused everywhere.
- **Spacing scale**: the short list of distances a product uses for all margins, padding, and gaps.
- **Grid**: a set of columns that elements align to, so that alignment lines repeat across a page and between pages.
- **Type scale**: the short list of font sizes a product uses, usually generated from a base size and a ratio.
- **Line height**: the distance between the baselines of consecutive lines of text, given as a multiple of the font size.
- **Color role**: the job a color does in an interface, such as surface, primary text, accent, or danger, to which a value is assigned for each theme.
- **Accent color**: the color reserved for the primary action and interactive elements, effective because it is used sparingly.
- **Relative luminance**: a measure of how light a color appears, from 0 for black to 1 for white, computed from its linearized red, green, and blue channels.
- **Contrast ratio**: the relative luminance of the lighter of two colors plus 0.05, divided by that of the darker plus 0.05; WCAG requires at least 4.5 to 1 for body text.

## Summary

- Decide the allowed values first. A short scale applied consistently reads as quality.
- Space expresses grouping: the gap inside a group is smaller than the gap around it, at every level.
- Use four or five type sizes from a ratio. Rank text with weight and color before reaching for size.
- Assign color by role, keep most of the screen neutral, and give the accent one meaning.
- Compute contrast for every pair in both themes. Light gray text is the most common failure.

## Review questions

1. Cards in a list have 16 px of padding and 8 px between cards. What will a viewer perceive, and what is the fix?
   <details><summary>Answer</summary>The gap between cards is smaller than the space inside them, so content in neighboring cards is closer together than content within one card is to its own edge. The cards blur into each other. Make the gap between cards larger than the padding, for example 24 px, so that each level of grouping uses a larger step than the one inside it.</details>
2. Generate a five-step type scale from a 16 px base with a ratio of 1.2, from one step below the base to three above, rounded to whole pixels.
   <details><summary>Answer</summary>16 / 1.2 = 13.33, rounded to 13. Then 16. Then 16 × 1.2 = 19.2, rounded to 19. Then 16 × 1.44 = 23.04, rounded to 23. Then 16 × 1.728 = 27.65, rounded to 28. The scale is 13, 16, 19, 23, 28.</details>
3. Compute the contrast ratio of a color with relative luminance 0.3595 against white, and against a dark surface with relative luminance 0.0088. What does the result tell you about using it in each theme?
   <details><summary>Answer</summary>Against white: (1 + 0.05) / (0.3595 + 0.05) = 1.05 / 0.4095 = 2.56, which fails for body text. Against the dark surface: (0.3595 + 0.05) / (0.0088 + 0.05) = 0.4095 / 0.0588 = 6.96, which passes. The same gray is unusable as text in the light theme and suitable as secondary text in the dark theme, so the role needs a different value in each.</details>
4. A design uses the accent color for the primary button, section headings, icons, and a decorative stripe. What has been lost?
   <details><summary>Answer</summary>The accent's meaning. It signals "you can act here" only while it is reserved for interactive things and used sparingly. Spread across headings and decoration it becomes background, and the primary button no longer stands out. Return headings, icons, and decoration to neutral colors.</details>
5. Why design the screen in gray before adding color?
   <details><summary>Answer</summary>Gray removes the strongest and cheapest signal, so the hierarchy has to come from structure: size, weight, spacing, and position. If the gray version reads correctly, color can reinforce it. If the design only works with color, the structure is weak, and people who cannot distinguish the colors will not be able to use it.</details>
