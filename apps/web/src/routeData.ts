import { defineRouteMiddleware } from '@astrojs/starlight/route-data';

// A page has no menu beside it. The contents open on request, and a book's own
// page lists them, so Starlight's list of links would only add weight.
export const onRequest = defineRouteMiddleware((context) => {
	context.locals.starlightRoute.sidebar = [];
});
