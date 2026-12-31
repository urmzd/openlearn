// A small picture for each title, for search results on pages without a shelf.
import type { APIRoute } from 'astro';
import { getImage } from 'astro:assets';
const pictures = import.meta.glob<{ default: ImageMetadata }>('../../assets/covers/*.webp', { eager: true });
export const GET: APIRoute = async () => {
	const rows = await Promise.all(Object.entries(pictures).map(async ([path, { default: src }]) => [
		path.split('/').at(-1)!.replace('.webp', ''),
		(await getImage({ src, width: 120, quality: 60 })).src,
	]));
	return new Response(JSON.stringify(Object.fromEntries(rows)), { headers: { 'Content-Type': 'application/json' } });
};
