# Language guides

Edit chapters and guide metadata in `languages/<slug>/`. Edit the reading order in `paths/<slug>/path.tsv`.
Run `node scripts/build-figures.mjs <slug>` here after changing figure data.
Run `./scripts/build-guide.sh` here to build the seven PDFs.
The Openlearn web build generates the pages and search index.

## Languages

| Guide | Script | Varieties |
|-------|--------|-----------|
| Arabic | Arabic | Modern Standard Arabic, with Levantine for everyday speech |
| French | Latin | France and Quebec |
| Japanese | Kana and kanji | Standard Japanese, with Kansai notes |
| Mandarin | Simplified characters with pinyin | Mainland Putonghua, with Taiwan notes |
| Russian | Cyrillic | Standard Russian |
| Spanish | Latin | Spain and Latin America |
| Tajik and Persian | Cyrillic and Perso-Arabic, side by side | Tajik, with Iranian Persian and Dari notes |
