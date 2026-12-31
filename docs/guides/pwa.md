# Web book reader

The web reader presents the same course manifests and Markdown sources as the PDF publisher. It is a static Astro and Starlight site with a mobile reading layout, chapter navigation, full-text search, and links to verified published PDFs.

## Learning principle

As code generation gets easier, understanding, reasoning, testing, and validation become more important. The books derive mechanisms from first principles, show the worked solution, and give readers opportunities to predict a result, explain a choice, or challenge an assumption before comparing their reasoning with the answer.

The interface supports that method: code, equations, and definitions remain visible alongside the explanation. Review answers keep their authored disclosure controls. Readers can pause and reason without animations hiding content or definitions requiring extra taps. A saved reading position helps them return; it does not certify understanding. See [How to read these books](../../content/references/how-to-read.md) for the complete reading method and [course authoring](courses.md#teaching-principle) for writing guidance.

## Find a book

The library shows a cover for each title, under the book you were reading. **All**, **Books**, **Guides**, **Languages** and **Paths** choose what is on the shelf. The number of chapters is under each cover, and your progress replaces it once you have started.

One search covers everything. It finds titles first, then chapters and sections by name, then passages in the text with your words marked. Each result shows its book. On the library page the address keeps your search, so Back returns to it. On any other page, press Search, `/` or Command K. Text results require a production build; titles and names work in development too.

A book opens with one line on what it is, a Start or Continue reading button, and its contents. A chapter with sections opens in place, and a check marks each section you finished. The introduction, the glossary and the PDF follow.

## Read and check your understanding

On a phone, the page is the text, like an e-reader. Tap the page to bring the controls: the way back, contents, search and settings at the top, and Previous, your section and Next at the bottom. Tap again, or read on, and they leave. On a wide screen, the header and the contents stay beside the text.

Openlearn keeps your place in each book. Continue reading opens the same line, also after you change the text size. **Aa** sets the text size and the theme. All of this stays on the device.

A chapter reads as one page. When you near the end of a section, the next section of the same chapter loads below it, and the address bar and title follow. A chapter ends with Previous at the left and Next at the right. Reaching a section's end marks it read.

A dotted term opens its definition. In a language guide on a phone, each phrase is an entry: what you mean, what you say, how it sounds, and when to use it.

Work each review question on paper before you open its answer. The copy button beside an answer copies the question and the book's answer as a prompt. Add your answer and send it to an AI assistant to confirm your reasoning. Before revealing a review answer, commit to your prediction and explain why it follows. Use the worked solution to check your reasoning, then identify a test, counterexample, or changed assumption that could challenge it. Compare the evidence with the requirement, including what remains untested.

Without JavaScript, each section remains available as its own page with previous and next links. Wide code listings, tables, and display equations scroll within the reading column on small screens.

## PDFs and device storage

A PDF link appears after a book's contents when `apps/web/release-assets.json` contains a matching published asset. Links point to a specific release rather than assuming a file exists in the latest release. Refresh the snapshot after publishing PDFs using the command in the [reader README](../../apps/web/README.md). Download a PDF to read offline; source packs remain available from [releases](https://github.com/urmzd/openlearn/releases/latest).

Reading position and completion markers stay in browser storage, with no account or synchronization server. Clearing site data removes them. The current reader has no offline-course download, note editor, or progress import/export controls. Existing stored records are retained when progress is updated.

## Development

Use Node.js 24, pnpm 11.6, and Python 3.11 or later.

```bash
cd apps/web
pnpm install --frozen-lockfile
pnpm test
pnpm build
node --test tests/build.test.mjs
pnpm preview --host 127.0.0.1
```

Select one course with `OPENLEARN_COURSE=mathematics pnpm build`, or omit the variable for the full library. Set `OPENLEARN_SITE_URL` to the deployment URL for the sitemap. Deploy at the root of the hostname; generated publication URLs use `/`.

## Implementation

| File | Responsibility |
|---|---|
| `scripts/sync-content.mjs` | Generates lesson pages, numbered book contents, navigation, and the course inventory from canonical sources |
| `release-assets.json` | Records verified PDF filenames and release URLs used to generate download links |
| `src/components/Shelf.astro` | Renders the library, local book filter, reading links, and PDF links |
| `src/lib/search.mjs`, `src/scripts/search.mjs` | Match titles and names, read the text index, and draw the results |
| `src/scripts/app.mjs` | Restores the last book, and connects the continuous reader to local progress |
| `src/lib/book-nav.mjs` | Decides a page's book, its Previous and Next, and its place, for the built pages and the scripts |
| `src/components/ReaderBar.astro`, `Pagination.astro`, `SiteTitle.astro` | Render the reading bar, the end of a page and the header's back link and steps |
| `src/scripts/bars.mjs` | Shows the controls on a tap or a long move up, and hides them on the way down |
| `src/lib/places.mjs` | Keeps the reader's place in each book |
| `scripts/answers.mjs` | Makes the text of an answer Markdown |
| `src/scripts/contents.mjs` | Fills the contents rail and sheet, and keeps the steps on the section on screen |
| `src/scripts/reader.mjs` | Loads subsequent sections, renders diagrams, follows the active section, returns to the saved place, and records what is read |
| `src/lib/learning.mjs` | Validates and merges stored records and calculates reading progress |
| `src/routeData.ts` | Limits the menu to the book being read |
| `src/components/BookCover.astro`, `src/lib/covers.mjs` | Set a title on its cover picture. [design/covers](../../apps/web/design/covers/README.md) holds the sheets and prompts |
| `src/styles/custom.css` | Defines the palette, the shelf, book pages, code and table containment, and print styling |
| `src/styles/reader.css`, `contents.css`, `bars.css` | Define reading typography, the contents, and the bars and settings |

The interface rules, and the tests that check them, are in [AGENTS.md](../../AGENTS.md).

The build still generates the web manifest, icons, and offline-worker assets through `scripts/build-pwa.mjs`. The current client does not register that worker or expose its course-download controls. The worker and its tests remain as compatibility infrastructure; they are separate from the active reading interface.
