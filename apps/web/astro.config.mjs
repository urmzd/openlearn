// @ts-check
import starlight from '@astrojs/starlight';
import { defineConfig } from 'astro/config';
import rehypeLanguide from './src/lib/rehype-languide.mjs';
import rehypeKatex from 'rehype-katex';
import remarkMath from 'remark-math';
import starlightLlmsTxt from 'starlight-llms-txt';
import course from './src/generated/course.json' with { type: 'json' };
import redirects from './src/generated/redirects.json' with { type: 'json' };

// Content is generated from the repo's READMEs by scripts/sync-content.mjs.
export default defineConfig({
	site: process.env.OPENLEARN_SITE_URL ?? 'https://openlearn.urmzd.com',
	trailingSlash: 'always',
	// My learning moved onto the shelf; old course pages moved to each book's front page.
	redirects,
	// The READMEs write LaTeX as $...$ and $$...$$, the way GitHub renders it.
	markdown: {
		remarkPlugins: [remarkMath],
		rehypePlugins: [rehypeKatex, rehypeLanguide],
	},
	integrations: [
		starlight({
			title: course.title,
			favicon: '/favicon.svg',
			description: course.description,
			social: [{ icon: 'github', label: 'GitHub', href: 'https://github.com/urmzd/openlearn' }],
			// The reader paints to the edges of a phone; navigation.css keeps controls clear of them.
			head: [{ tag: 'meta', attrs: { name: 'viewport', content: 'width=device-width, initial-scale=1, viewport-fit=cover' } }],
			customCss: ['katex/dist/katex.min.css', './src/styles/custom.css'],
			components: {
				Head: './src/components/Head.astro',
				PageTitle: './src/components/PageTitle.astro',
				PageFrame: './src/components/PageFrame.astro',
				Header: './src/components/Header.astro',
				Sidebar: './src/components/Sidebar.astro',
				Pagination: './src/components/Pagination.astro',
				Footer: './src/components/Footer.astro',
				SiteTitle: './src/components/SiteTitle.astro',
				SocialIcons: './src/components/SocialIcons.astro',
				ThemeSelect: './src/components/ThemeSelect.astro',
			},
			// Code blocks take their surfaces from the site palette in custom.css.
			expressiveCode: {
				themes: ['github-dark', 'github-light'],
				useStarlightUiThemeColors: true,
				styleOverrides: { borderRadius: '0.5rem', codeFontFamily: 'var(--__sl-font-mono)' },
			},
			plugins: [starlightLlmsTxt()],
			routeMiddleware: './src/routeData.ts',
			// Contents lists the headings of the section being read.
			tableOfContents: false,
			// The reader renders its own chapter list; see src/components/Sidebar.astro.
			sidebar: [{ label: 'Library', link: '/' }],
		}),
	],
});
