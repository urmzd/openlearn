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

The reader is for ease, readability and focus, on a phone first. `apps/web/tests/reader-ui.test.mjs` and `build.test.mjs` fail when a rule marked **checked** is broken.

- **Next is at the right edge, Previous at the left. Checked.** This holds in the reading bar, at the end of a chapter and in the desktop header. The owner, 2026-12-31: "a next page shouldn't be located on the left side of the scroll bar".
- **The page is the text.** On a phone both bars leave on the way down and return on a short move up. Nothing else stays fixed. **Checked** for the scroll rule.
- **One navigation system on a phone. Checked.** The header goes back one level, the reading bar opens the contents. Do not add a menu button or a second fixed bar.
- **No chevrons. Checked.** An eye shows and a slashed eye hides, last in its row. An arrow has a shaft.
- **Main action first.** A book opens with Start or Continue, above its introduction.
- **One count.** A book's sections come from `sectionsOf` in `src/lib/book-nav.mjs`, without references. **Checked.**
- **Touch targets are at least 44 by 44 pixels.** Text size steps are in `src/lib/text-size.mjs`.
- **The title, the text and Next share two edges**, set by `--sl-content-width`.
