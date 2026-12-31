# Book covers

Each title on the shelf has one cover. The pictures are original. OpenAI image generation made them on 2026-12-31 for this site, through the Codex command line, in the style of the [urmzd.com project covers](https://github.com/urmzd/urmzd.com/blob/main/design/artwork-sources.md). One of those sheets was the style reference. No third-party picture was supplied.

A cover shows the **idea** of a book, not its interface or its subject matter. The title is live text over the picture, never part of it.

## Add or change a cover

1. Write one line for the new picture: the ground colour, then one clear subject.
2. Generate a sheet of four panels with the prompt below. Attach an existing sheet as the style reference.
3. Look at the sheet at full size. Check for letters, extra limbs, cut subjects and a busy top.
4. Save it here as `sheet-<n>.webp`, and add the title to `src/lib/covers.mjs`.
5. Run `node scripts/cut-covers.mjs`, build, and look at the shelf in light and dark.

The build test fails when a title has no cover, or shares one.

## The prompt

> The attached image is a style reference only: fine engraved ink line with soft gouache colour on textured paper, warm antique light, one clear subject. Match that hand and that paper. Do not copy its subjects.
>
> one sheet of FOUR separate book cover illustrations in an exact 2 by 2 grid. Each panel is exactly half the width and half the height, a tall 2:3 portrait. The panels touch with no gap, no border, no frame and no drop shadow.
>
> Every panel follows the same layout:
> - The top 38 percent is a calm, nearly plain area of the panel's ground colour with only paper texture. Nothing important is there, because a title is set on it later.
> - One single subject fills the lower 60 percent, centred, fully inside the panel, with a small margin at the left and right.
> - The subject shows the idea of the book. It is recognisable at the size of a postage stamp.
> - No text, letters, numbers, logos, signatures or watermarks anywhere. No people's faces.
>
> Panels:

## The panels

| Sheet | Panel | Picture |
| --- | --- | --- |
| 1 | Top left | On deep navy blue: a brass and walnut Jacquard loom weaving fine luminous gold threads into a small patterned cloth. |
| 1 | Top right | On warm cream paper: a nautilus shell cut in half to show its spiral, with fine geometric construction arcs drawn around it and a small brass compass beside it. |
| 1 | Bottom left | On deep forest green: a square hedge maze seen from high above at an angle, with one thin golden path that leads through it to the centre. |
| 1 | Bottom right | On muted terracotta: an old wooden apothecary cabinet of many small drawers, three drawers open with glowing glass marbles sorted by colour. |
| 2 | Top left | On soft sage grey-green: two beams of pale timber in a precise interlocking Japanese wood joint, drawn slightly apart so the fit is visible, with a wooden mallet beside it. |
| 2 | Top right | On dark storm teal: a stone lighthouse on a rock with a steady warm beam, heavy waves around its base. |
| 2 | Bottom left | On deep plum: a glass prism on a small brass stand that splits one thin white ray into a clean band of colours. |
| 2 | Bottom right | On warm ochre: an arched wooden door with one beautiful curved brass handle shaped for a hand, slightly open with light behind it. |
| 3 | Top left | On pale sky blue-grey: a surveyor's brass theodolite on a wooden tripod on a grassy hilltop, with a worn leather satchel at its foot. |
| 3 | Top right | On deep burgundy: two empty wooden chairs that face each other across a small round table with one lit lamp. |
| 3 | Bottom left | On soft coral pink: a white homing pigeon in flight, wings open, with a small sealed letter tied to its leg. |
| 3 | Bottom right | On midnight blue-black: a brass telescope on a stand that points up at a thin drawn constellation of small gold stars near the subject, not in the top area. |
| 4 | Top left | On warm stone beige: a free-standing stone arch with its keystone glowing faintly gold, a few loose cut stones at its foot. |
| 4 | Top right | On deep turquoise: a quiet Arab courtyard arch with carved stucco, a hanging brass lantern and a small orange tree in fruit. |
| 4 | Bottom left | On dusty pale blue: a small round Paris cafe table with a cup of coffee, a croissant and a folded striped napkin, one bentwood chair beside it. |
| 4 | Bottom right | On soft misty grey-white: a red torii gate that stands in calm shallow sea, with one branch of red maple leaves at its side. |
| 5 | Top left | On pale jade green: a small wooden Chinese pavilion with curved eaves on a rock in a still lake, with karst hills faint behind it. |
| 5 | Top right | On cold winter blue: a polished brass samovar with a glass of tea in a metal holder, on a small table with a few snowy birch twigs. |
| 5 | Bottom left | On sunny golden yellow: a Spanish guitar that leans against a low wall of blue and white painted tiles, with a clay pot of red geraniums. |
| 5 | Bottom right | On deep lapis blue: one opened pomegranate and a small turquoise glazed bowl on a folded suzani cloth, with snowy Pamir peaks small and faint behind them. |
