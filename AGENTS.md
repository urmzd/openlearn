# Working on Openlearn

Openlearn publishes technical books and language guides as a website, PDFs and source packs. The web reader is in `apps/web`; its behaviour is described in [the reader guide](docs/guides/pwa.md) and its commands in [the reader README](apps/web/README.md).

## Interface rules

The reader exists for ease, readability and focus, on a phone first. These rules hold on every screen.

- **Forward is on the right.** Next is the last control on the right and the strongest one, within reach of a thumb on a phone or an upright tablet and at the top right on a wide screen. It is never on the left, and never only at the end of a scroll. An arrow that means forward points right and sits at the right edge of its control.
- **No chevrons and no disclosure arrows**, on any control, list, menu or summary. The glyphs in `apps/web/src/lib/icons.mjs` are the ones to use.
- **Show and hide are an eye and a struck eye**, never a button with a word.
- **A control looks like something to press.** It has a border or a fill and at least a 44 pixel target on a phone. Coloured words alone are not a control.
- **Two buttons, one under the other, have the same width**, and the left edges, marks and counts of a list line up. A list keeps the same columns at every depth, and the current row does not change weight.
- **Categories are pills.** They are not a run of words in a sentence.
- **One name for each thing.** The list of chapters is Contents everywhere, and the opening page of a chapter is Introduction.
- **The text comes first.** Bars leave the screen while the reader reads down the page. Do not add a control to the reading view when Contents or Reading settings can hold it.
- **Content is never grey.** Objectives, quotations and answers use the ink colour. Muted text is for positions, times and captions.

## Before you finish a change to the reader

- Run `pnpm test`, `pnpm build` and `node --test tests/build.test.mjs` in `apps/web`. `OPENLEARN_COURSE=data-engineering pnpm build` builds one book in seconds.
- Look at a library page, a book's front page and a section at 320, 390 and 1280 pixels, in light and dark, and at a section on a phone held sideways (844 by 390). Check alignment before you show a screenshot.
- `tests/build.test.mjs` fails if Next stops being the last control or a chevron appears. When a rule above is corrected, add a check for it there.
- Keep the links in the header, the reading bar and the page end working without JavaScript.
- Reading progress records position. Do not present it as mastery.
