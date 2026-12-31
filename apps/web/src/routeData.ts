import { defineRouteMiddleware } from '@astrojs/starlight/route-data';
import { bookPage } from './lib/page';

// Only pages of a book get the reader: its colours, contents and reading bar.
export const onRequest = defineRouteMiddleware((context) => {
	const route = context.locals.starlightRoute;
	if (!bookPage(context.url.pathname).course) route.hasSidebar = false;
});
