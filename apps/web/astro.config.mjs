// @ts-check
import starlight from '@astrojs/starlight';
import { defineConfig } from 'astro/config';
import rehypeCodeJoints from './src/lib/rehype-code-joints.mjs';
import rehypeEntries from './src/lib/rehype-entries.mjs';
import rehypeLanguide from './src/lib/rehype-languide.mjs';
import rehypeSearch from './src/lib/rehype-search.mjs';
import rehypeKatex from 'rehype-katex';
import remarkMath from 'remark-math';
import starlightLlmsTxt from 'starlight-llms-txt';
import sidebar from './src/generated/sidebar.json' with { type: 'json' };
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
		rehypePlugins: [rehypeKatex, rehypeSearch, rehypeLanguide, rehypeCodeJoints, rehypeEntries],
	},
	integrations: [
		starlight({
			title: course.title,
			favicon: '/favicon.svg',
			description: course.description,
			social: [{ icon: 'github', label: 'GitHub', href: 'https://github.com/urmzd/openlearn' }],
			customCss: ['katex/dist/katex.min.css', './src/styles/custom.css'],
			components: {
				Head: './src/components/Head.astro',
				PageTitle: './src/components/PageTitle.astro',
				Search: './src/components/Search.astro',
				Footer: './src/components/Footer.astro',
				SiteTitle: './src/components/SiteTitle.astro',
				SocialIcons: './src/components/Empty.astro',
				ThemeSelect: './src/components/HeaderSettings.astro',
				MobileMenuToggle: './src/components/Empty.astro',
				MobileMenuFooter: './src/components/Empty.astro',
				MobileTableOfContents: './src/components/Empty.astro',
			},
			// Code blocks take their surfaces from the site palette in custom.css.
			expressiveCode: {
				themes: ['github-dark', 'github-light'],
				useStarlightUiThemeColors: true,
				styleOverrides: { borderRadius: '0.5rem', codeFontFamily: 'var(--__sl-font-mono)' },
			},
			plugins: [starlightLlmsTxt()],
			routeMiddleware: './src/routeData.ts',
			// Sections read top to bottom; the menu already lists them.
			tableOfContents: false,
			sidebar,
		}),
	],
});
