// Cut the generated sheets into one cover for each title. Each sheet holds four
// panels in two columns. The cut drops four pixels at every edge, where one
// panel can bleed into the next. Run it after a sheet changes:
//   node scripts/cut-covers.mjs
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import sharp from 'sharp';
import { covers } from '../src/lib/covers.mjs';

const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
const EDGE = 4;
for (const [id, { sheet, panel }] of Object.entries(covers)) {
	const source = sharp(path.join(ROOT, `design/covers/sheet-${sheet}.webp`));
	const { width, height } = await source.metadata();
	const [w, h] = [Math.floor(width / 2), Math.floor(height / 2)];
	await source
		.extract({ left: (panel % 2) * w + EDGE, top: Math.floor(panel / 2) * h + EDGE, width: w - 2 * EDGE, height: h - 2 * EDGE })
		.resize(480, 720, { fit: 'cover' })
		.webp({ quality: 84 })
		.toFile(path.join(ROOT, `src/assets/covers/${id}.webp`));
}
console.log(`${Object.keys(covers).length} covers`);
