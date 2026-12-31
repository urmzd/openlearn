// Builds the site's pages from the repository's own sources:
//   languages/<slug>/guide.json     title, script, varieties, script-to-lang map
//   languages/<slug>/chapters/*.md  one page for each chapter
//   languages/<slug>/figures/*.svg  figures a chapter shows (x-dark.svg for dark)
//   paths/<slug>/                   the staged path on each guide's front page
// Nothing here is edited by hand. Change the sources, then run `pnpm sync`.
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const SITE = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
const ROOT = path.resolve(SITE, '../../packs/languide');
const DOCS = path.join(SITE, 'src/content/docs/languages');
const GENERATED = path.join(SITE, 'src/generated');
const FIGURES = path.join(SITE, 'public/repo/languages');
const REPO = 'https://github.com/urmzd/openlearn';

// One name for each chapter, the same in every guide.
const CHAPTER_TITLES = {
	cover: 'About this guide',
	'core-phrases': 'Core phrases',
	'language-foundations': 'Language foundations',
	pronunciation: 'Pronunciation',
	'writing-systems': 'Writing system',
	'directions-navigation': 'Directions',
	transportation: 'Transportation',
	restaurants: 'Restaurants',
	shopping: 'Shopping',
	hotels: 'Hotels',
	'cultural-guide': 'Cultural guide',
	'work-and-business': 'Work and business',
};

export const chapterSlug = (file) => path.basename(file, '.md').replace(/^\d+-/, '');
export const chapterTitle = (file) => {
	const slug = chapterSlug(file);
	return CHAPTER_TITLES[slug] ?? slug.replace(/-/g, ' ').replace(/^./, (c) => c.toUpperCase());
};

export function parsePath(tsv) {
	return tsv.split('\n').filter((line) => line.trim() && !line.startsWith('#')).map((line) => {
		const [stage, title, files, done] = line.split('\t');
		return { stage: Number(stage), title, files: files.split(',').map((file) => file.trim()), done };
	});
}

// The path README: the paragraphs before the first "##" introduce the path,
// the rest (the session routine) follows the stages.
export function parseReadme(markdown) {
	const body = markdown.replace(/^# .*\n+/, '');
	const cut = body.search(/^## /m);
	const intro = (cut === -1 ? body : body.slice(0, cut)).trim()
		.replace(/are in \[`path\.tsv`\]\(path\.tsv\)/, 'are listed below')
		.replace(/\]\(path\.tsv\)/g, `](${REPO}/tree/main/packs/languide/paths/)`);
	const [lead, ...rest] = intro.split(/\n{2,}/);
	return { lead, rest: rest.join('\n\n'), after: cut === -1 ? '' : body.slice(cut).trim() };
}

const svgSize = (file) => {
	const box = fs.readFileSync(file, 'utf8').match(/viewBox="[\d.]+ [\d.]+ ([\d.]+) ([\d.]+)"/);
	return box ? { width: Math.round(Number(box[1])), height: Math.round(Number(box[2])) } : {};
};

const frontmatter = (fields) => `---\n${Object.entries(fields).map(([key, value]) => `${key}: ${JSON.stringify(value)}`).join('\n')}\n---\n\n`;
const write = (file, text) => { fs.mkdirSync(path.dirname(file), { recursive: true }); fs.writeFileSync(file, text); };
const escape = (text) => text.replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;').replace(/"/g, '&quot;');

export function syncLanguages(library, sidebar) {
	const figures = {};
	const slugs = fs.readdirSync(path.join(ROOT, 'languages'))
		.filter((slug) => fs.existsSync(path.join(ROOT, 'languages', slug, 'guide.json'))).sort();

	const guides = slugs.map((slug) => {
		const dir = path.join(ROOT, 'languages', slug);
		const meta = JSON.parse(fs.readFileSync(path.join(dir, 'guide.json'), 'utf8'));
		const href = `/languages/${slug}/`;
		const chapters = fs.readdirSync(path.join(dir, 'chapters')).filter((file) => /^\d+-.+\.md$/.test(file)).sort()
			.map((file) => ({ file, source: `languages/${slug}/chapters/${file}`, title: chapterTitle(file), url: `${href}${chapterSlug(file)}/` }));
		const stages = parsePath(fs.readFileSync(path.join(ROOT, 'paths', slug, 'path.tsv'), 'utf8')).map((stage) => ({
			...stage,
			chapters: stage.files.map((source) => {
				const chapter = chapters.find((entry) => entry.source === source);
				if (!chapter) throw new Error(`paths/${slug}/path.tsv: stage ${stage.stage} names ${source}, which is not a chapter`);
				return { title: chapter.title, url: chapter.url };
			}),
		}));
		return { slug, ...meta, href, pdf: `${REPO}/releases/latest/download/openlearn-${slug}-guide.pdf`, chapters, stages };
	});

	for (const guide of guides) {
		const { slug, chapters, stages } = guide;
		const pages = [{ title: 'Path', url: guide.href }, ...chapters];
		const neighbor = (index) => (pages[index] ? { link: pages[index].url, label: pages[index].title } : false);

		// Front page: who the path is for, where to start, the stages, a session.
		const readme = parseReadme(fs.readFileSync(path.join(ROOT, 'paths', slug, 'README.md'), 'utf8'));
		const first = stages[0];
		const stageList = stages.map((stage) => `<li class="stage">
<h3 id="stage-${stage.stage}">${escape(stage.title)}</h3>
<p>${escape(stage.done)}</p>
<p class="stage-read">${stage.chapters.map((chapter) => `<a href="${chapter.url}">${escape(chapter.title)}</a>`).join('')}</p>
</li>`).join('\n');
		write(path.join(DOCS, slug, 'index.md'), frontmatter({
			title: guide.title,
			description: `${guide.title} phrase guide: ${guide.varieties}. ${stages.length} stages in 30-minute sessions.`,
			tableOfContents: false,
			prev: false,
			next: neighbor(1),
		}) + `${readme.lead}

<div class="book-actions">
<a class="primary" data-begin="language-${slug}" href="${first.chapters[0].url}">Start stage 1: ${escape(first.title)}</a>
<p data-course-progress="language-${slug}">${chapters.length} sections</p>
</div>

${readme.rest}

## Stages

<ol class="stages">
${stageList}
</ol>

${readme.after}

<p class="book-links"><a href="${guide.pdf}">Download PDF</a></p>
`);

		chapters.forEach((chapter, index) => {
			let body = fs.readFileSync(path.join(ROOT, chapter.source), 'utf8').replace(/^# .*\n+/, '');
			// A chapter that uses "#" for its sections moves every heading one level down.
			if (/^# /m.test(body)) body = body.replace(/^(#{1,5}) /gm, '#$1 ');
			// Links between chapters become site routes.
			body = body.replace(/\]\((\d+-[a-z-]+)\.md(#[^)]*)?\)/g, (_, name, hash = '') => `](${guide.href}${chapterSlug(name)}/${hash})`);
			// Figures are served from /figures/<slug>/, with the dark variant when one exists.
			body = body.replace(/\]\(\.\.\/figures\/([\w-]+\.svg)\)/g, (_, name) => {
				const source = path.join(ROOT, 'languages', slug, 'figures', name);
				if (!fs.existsSync(source)) throw new Error(`${chapter.source}: figure ${name} is missing`);
				const url = `/repo/languages/${slug}/${name}`;
				const dark = name.replace(/\.svg$/, '-dark.svg');
				const hasDark = fs.existsSync(path.join(path.dirname(source), dark));
				fs.mkdirSync(path.join(FIGURES, slug), { recursive: true });
				for (const file of hasDark ? [name, dark] : [name]) fs.copyFileSync(path.join(path.dirname(source), file), path.join(FIGURES, slug, file));
				figures[url] = { ...svgSize(source), dark: hasDark ? `/repo/languages/${slug}/${dark}` : null };
				return `](${url})`;
			});
			write(path.join(DOCS, slug, `${chapterSlug(chapter.file)}.md`), frontmatter({
				title: chapter.title,
				description: `${chapter.title} in the ${guide.title} phrase guide.`,
				editUrl: `${REPO}/edit/main/packs/languide/${chapter.source}`,
				prev: neighbor(index),
				next: neighbor(index + 2),
			}) + body);
		});
	}

	write(path.join(GENERATED, 'languages.json'), JSON.stringify({ guides, figures }));
	for (const guide of guides) {
		sidebar.push({
			label: guide.title,
			items: [{ label: 'Path', link: guide.href }, ...guide.chapters.map(({ title, url }) => ({ label: title, link: url }))],
		});
		library.courses.push({
			id: 'language-' + guide.slug, kind: 'language', title: guide.title,
			description: guide.varieties + '. ' + guide.script + '.',
			href: guide.href, pdf: guide.pdf,
			lessons: guide.chapters.map(({ source, title, url }, chapter) => ({
				key: 'packs/languide/' + source, title, url, chapter, chapterTitle: title,
			})),
		});
	}
}
