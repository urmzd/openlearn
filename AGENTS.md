# Openlearn

Free technical books and language guides, published as a website, PDFs and source packs from one set of Markdown files.

- Content and manifests: `content/`, `packs/`, `openlearn.json`. See [course authoring](docs/guides/courses.md).
- Website: `apps/web` (Astro and Starlight). See [the web reader](docs/guides/pwa.md).
- `apps/web/src/content/docs`, `apps/web/src/generated` and `apps/web/public/app` are generated. Change `apps/web/scripts/` instead.

## Check the website

```bash
cd apps/web
pnpm test
pnpm build
node --test tests/build.test.mjs
```

Then open the build at 390 and 1440 pixels wide, in light and dark, and read the screenshots.

## Reader interface rules

Every page reads like an e-reader, on a phone and on a desktop. The owner, 2026-12-31: "still way too clustered; think about if someone was reading a book on a kindle", and of the desktop: "why does the background colour change when we go from book to reading; and why is there multiple search bars and such? is that really needed?" `apps/web/tests/reader-ui.test.mjs`, `places.test.mjs` and `build.test.mjs` fail when a rule marked **checked** is broken.

- **The page is the text. Checked.** No box, chip, rule or progress strip sits on it, and white space opens a section. Controls wait for a tap, a long move up or the keyboard, and they have no frames.
- **It opens where the reader stopped. Checked.** A place is a block and a share of it, one for each book, so it holds when the text size changes. See `src/lib/places.mjs`.
- **Next is at the right edge, Previous at the left. Checked.** The owner, 2026-12-31: "a next page shouldn't be located on the left side of the scroll bar". This holds in the bar, at the end of a chapter and in the desktop header.
- **A definition comes on request.** Tap a dotted term. Do not list definitions on the page as well.
- **An answer is one quiet line. Checked** for Markdown: its text must render, never show its marks.
- **A phrase is an entry on a phone.** What you mean, what you say, how it sounds, and when. Never a table cut at the edge.
- **A row of sentences is an entry on a phone too. Checked.** Its first cell is the title, and each other cell follows its column's name. A table of numbers or letters is for scanning and stays a table. See `src/lib/rehype-entries.mjs`.
- **One frame. Checked.** A way back, contents, search and settings at the top, and an arrow at each side. No sidebar, breadcrumb, location or second bar on any screen. The contents open on request.
- **One paper. Checked.** The shelf and the books share one set of colours, in `custom.css`.
- **A shade means it scrolls. Checked.** Nothing is drawn on a table or formula that fits.
- **No chevrons. Checked.** An eye shows and a slashed eye hides. An arrow has a shaft.
- **A book opens with one line, Start or Continue, and its contents.** Its longer introduction comes after.
- **One search. Checked.** It finds titles, then chapters and sections by name, then the text, and each result shows its book's cover. The shelf holds it, and other pages open the same one in a dialog. Do not add a filter or a second field.
- **A title is a cover. Checked.** The shelf is one wall of covers, five to a row on a desktop and two on a phone. Tabs choose a kind. No heading breaks a row. Each picture shows the book's idea, and the title is live text on it. See [how to add one](apps/web/design/covers/README.md).
- **Touch targets are at least 44 by 44 pixels**, also where no frame shows it.
- **Look at it in the iOS Simulator.** Safari's own bar floats over the page, and a desktop browser does not show that.

Astro caches rendered Markdown. After a change to a plugin in `src/lib`, delete `apps/web/node_modules/.astro` before you build.
