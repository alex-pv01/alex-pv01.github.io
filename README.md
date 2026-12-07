# alex-pv01.github.io

Personal academic website of Àlex Pujol Vidal, PhD student at the Visual Analysis and Perception Lab, Aalborg University: <https://alex-pv01.github.io>.

It is a static site with plain HTML, CSS and JavaScript. GitHub Pages serves the `main` branch as is. The one script, `tools/build.py`, makes a page for each post and the sitemap (see [Write a post](#write-a-post)). The interface is available in English, Catalan and Danish, with light and dark themes.

## Structure

| Path | What it is |
| --- | --- |
| `index.html` | Home: the portrait on the first screen, then the latest papers and software, news, publications and thoughts (see below) |
| `publications.html` | Peer-reviewed publications |
| `papers/<id>.html` | A paper's project page (see [Project pages](#project-pages)); its figures are in `img/papers/<id>/` |
| `papers/project.css` | The project pages' own styles: they use none of `styles.css` |
| `thoughts.html` | Blog index, built in the browser from `thoughts/posts.json` |
| `thoughts/post.html` | Renders one Markdown post: `post.html?md=<file>.md` |
| `thoughts/*.md` | Blog posts |
| `thoughts/<slug>.html` | A post's own page, made by `tools/build.py` from `post.html`: do not edit |
| `tools/build.py` | Makes the posts' pages and `sitemap.xml` (with the project pages); hides the thoughts page while it has no posts |
| `tools/icons.py` | Makes the icon font with only the icons the site uses (see [Icons](#icons)) |
| `sitemap.xml`, `robots.txt` | For search engines: the pages to index |
| `404.html` | Shown by GitHub Pages for any address it does not have |
| `translations/{en,cat,dk}.json` | Interface text in each language |
| `js/language.js` | Language switcher, applies `translations/*.json` |
| `js/theme.js` | Light/dark theme, follows the system setting until toggled |
| `js/mobile-menu.js` | Menu button for the theme and language controls on small screens |
| `js/home.js` | Fills the home page's sections and centres the portrait on the first screen |
| `js/posts.js` | Reads the posts' front matter, for the home and thoughts pages |
| `js/project.js` | The BibTeX copy button of the project pages |
| `data/software.json`, `data/news.json` | Software and news shown on the home page |
| `img/me.jpeg`, `img/me-300.jpg` | The portrait: full size for link previews, 300 px for the home page |
| `img/software/` | Pictures for the software cards |
| `js/motif.js` | The animated background (see below) |
| `styles.css` | All shared styles; colours are CSS variables at the top |
| `fonts/` | The fonts, served from the site itself: CMU Serif (headings), Atkinson Hyperlegible (text) and Fira Code (labels), and Google Sans and Noto Sans for the project pages, all under the SIL Open Font License; and the icons (Bootstrap Icons, MIT) |
| `favicon.svg`, `favicon.ico`, `apple-touch-icon.png` | The green "À" icon, from the CMU Serif bold glyph. The SVG turns a lighter green in dark mode; the ICO is the fallback for browsers without SVG icons |
| `.nojekyll` | Tells GitHub Pages to serve files as they are, without Jekyll |

## Colours and background

Three colours, fire, water and plant, are CSS variables at the top of `styles.css`. Each has three forms: the plain one for drawings (`--fire`), a darker one for text with enough contrast (`--fire-ink`), and a pale one for fills (`--fire-tint`).

The background is the Farey tessellation and its Ford horocycles, built in the Lorentz (hyperboloid) model and projected so that the boundary circle sits just off screen. Geodesics are drawn in water, horocycles in fire. It drifts slowly and leans towards the pointer, stays still when the system asks for reduced motion, and fades out behind the text column. The constants at the top of `js/motif.js` set its depth and density.

## Run locally

The pages load translations and posts with `fetch`, which does not work from `file://`. Serve the folder instead:

```sh
python3 -m http.server 8000
# open http://localhost:8000
```

## Write a post

1. Create `thoughts/<slug>.md`. The file name may only contain letters, digits, `_` and `-`. It starts with front matter:

   ```markdown
   ---
   title: Title of the post
   date: 2026-12-01
   tags: [hyperbolic geometry, video]
   ---

   <p class="frst">First paragraph, with a drop cap.</p>

   ## A section
   ```

   `date` is written `YYYY-MM-DD`, and sorts the posts, newest first; the script stops on any other form. `tags` must sit on one line, in brackets. The title may hold HTML such as `<em>`, so a `<` that is not a tag is written `&lt;` (the script stops otherwise). Quotes around a value are dropped, but nothing in it is unescaped: wrap a title that holds double quotes in single quotes.

2. Add the file name to `thoughts/posts.json`:

   ```json
   ["<slug>.md"]
   ```

3. Make its page and update the sitemap:

   ```sh
   python3 tools/build.py
   ```

   The post's address is `thoughts/<slug>.html`, a copy of `post.html` with the title, description and address already in its `<head>`, for search engines and link previews, which do not run JavaScript. Run it again after changing a post's title, date or description, after removing a post, and after editing `post.html`. A post without its page still opens, through `404.html`, but search engines will not find it.

   While there are no posts, the thoughts page is hidden: the script hides every link to it (`<li data-posts>`), marks it `noindex` and leaves it out of the sitemap. With the first post it undoes all three.

The description shown by search engines and link previews is the first paragraph of prose (headings, images and blocks of maths are skipped), cut to 160 characters; the script warns when it comes out under 70. To write it yourself, add `description: ...` to the front matter.

What the renderer supports:

- **Markdown**, GitHub-flavoured, through [marked](https://marked.js.org/). A single line break is kept as a line break.
- **Maths**, through [MathJax](https://www.mathjax.org/): `$...$` inline, `$$...$$` or `\begin{equation}...\end{equation}` for display, numbered equations with `\label` / `\eqref`.
- **Margin notes**: `<p class="note">...</p>` floats in the right margin on wide screens and turns into an inline note on narrow ones.
- **Contents**: every `##` and `###` heading appears in the table of contents on the left, which highlights the current section while scrolling.
- **Colour highlights**: `<span style="color: var(--highlight-first);">` (green), `--highlight-second` (orange), `--highlight-third` (blue).
- **Figures**: put images in `thoughts/assets/` and reference them as `assets/<file>`. Raw HTML such as `<figure>` and `<figcaption>` passes through.

Posts are written in one language; only the interface around them is translated.

## The home page

Below the portrait, the home page has four sections, filled by `js/home.js` from the site's data. A section with nothing in it stays hidden. The home page has no menu: the Publications and Thoughts sections end with a link to their pages.

| Section | Comes from | Shows |
| --- | --- | --- |
| Latest articles & software | papers marked `data-selected` in `publications.html`, and `data/software.json` | at most 5 of each, as cards |
| News | `data/news.json` | 11, the older ones behind a button |
| Publications | `publications.html` | at most 11, as on that page (figure, authors, abstract, links), then a link to it |
| Thoughts | `thoughts/posts.json` | at most 11, then a link to the page |

## Add a publication

Edit the list in `publications.html`, newest first. Each paper is one `<article class="paper">`: a figure (an `<img>` inside `.paper-fig`, or the coloured placeholder), the venue, the title linked to the paper, the authors separated by commas, each linked to their ORCID iD when they have one (your own name as `<b class="me">`, with the surnames in `<span class="surname">`, as in the other papers), the abstract and the links. This page is not translated.

The home page reads the same file. Attributes on the `<article>` set how the paper appears there:

- `id`: its anchor (`publications.html#<id>`), and the name of its project page, if it has one.
- `data-short`: the short title in bold on the card.
- `data-tagline`: the one line under it.
- `data-selected`: the paper is among the latest on the home page.

A card in the latest papers opens the paper itself, where its title links to.

## Project pages

A paper can have a page of its own, `papers/<id>.html`, named after the `id` of its `<article>`. `papers/hyperbolic-unlearning.html` is the model: copy it and replace its contents. It has the title, the authors with their affiliations, the venue, the links (paper, supplementary, arXiv, code, BibTeX), a figure, the abstract, the method, the main results, and the BibTeX. Everything on it comes from the paper: the abstract as published, the figures from the arXiv source, the numbers of its tables as printed.

These pages do not look like the rest of the site. They have the layout that project pages usually have, that of the [Nerfies](https://nerfies.github.io) page: a centred title, the authors, dark round buttons, a first figure, then centred headings over a justified column. `papers/project.css` holds all of it and nothing comes from `styles.css`: no dark theme, no languages, no background drawing, only a bar at the top that leads back to the site. Its fonts are Google Sans and Noto Sans, served from `fonts/` (Latin subset).

- **The header** is `<header class="hero">`: each author and each affiliation in a `<span class="author-block">`, so that none is split between two lines, and each link an `<a class="button">` that starts with its icon, `<span class="icon pdf">`, `arxiv`, `github` or `quote`. The icons are drawn by `papers/project.css` (Bootstrap Icons, and arXiv's mark from [Simple Icons](https://simpleicons.org/)).
- **Figures** go in `img/papers/<id>/`, on a white background: PNG for plots and diagrams, JPG for those with photographs. The first one, in `<section class="teaser">`, comes right under the links. A figure can be as wide as the page (960 px on screen, so about 1500 px wide); those shown side by side (`<div class="panels two">`, `three` or `four`) are about 640 px; `<figure class="narrow">` centres one that should stay smaller. `preview.png` or `preview.jpg`, 1200 × 630, is the picture of link previews (`og:image`) and of the paper on the publications page.
- **Equations** are typeset once with MathJax and kept as inline SVG, which follows the text colour, so that the page loads no MathJax.
- **Tables** of results are `<table class="results">` inside `<div class="table-scroll">`, which scrolls sideways when the table is wider than the screen. `<tr class="group">` starts a group of rows, under a heavier rule. A difference after a value is `<span class="delta">(+3.8)</span>`, or `delta down` when it is negative.
- **The `<head>`** holds the paper's own title, description, address, `og:` tags and structured data (`ScholarlyArticle`); update all of them.

Then link it from the paper in `publications.html`, first among its links (`<a class="page" href="papers/<id>.html">Project page</a>`), and run `python3 tools/build.py`, which adds every `papers/*.html` to the sitemap.

## Add software or news

`data/software.json` lists the software cards, the first 5 shown. A card's picture is shown at most about 190 px wide, so 600 × 450 px (4:3) is enough even on phone screens:

```json
[{ "name": "rft", "text": "One line about it", "url": "https://...", "image": "img/software/rft-tree.jpg" }]
```

`data/news.json` lists the news, newest first. `date` is a year and month; `text` may hold links (`<a href="...">`) and emphasis:

```json
[{ "date": "2026-11", "text": "Paper accepted at <a href=\"https://...\">a workshop</a>" }]
```

## Icons

Icons are [Bootstrap Icons](https://icons.getbootstrap.com/), written as `<i class="bi bi-NAME"></i>`. Only the ones the site uses are in `fonts/bootstrap-icons.woff2` (2 KB instead of 130 KB). To use another, add its name to `ICONS` in `tools/icons.py` and run it; it needs two packages and the network:

```sh
pip install fonttools brotli
python3 tools/icons.py
```

It rewrites the font and the icons' classes in `styles.css`. The ORCID icon is not one of them: `bi-orcid` draws `img/orcid.svg`.

## Translations

Any element with `data-i18n="section.key"` gets its text from `translations/<lang>.json`. Add `data-i18n-html` when the translation contains HTML such as links. The text written in the HTML is the English fallback shown before the translations load. A new key has to be added to all three JSON files.

Content added by JavaScript after the page loads can be translated with `window.i18n.apply(element)`.

## Search engines and link previews

- **Titles and descriptions**: each page's `<head>` holds its English title and description, which is what search engines and link previews read. The translated ones are under `meta` in `translations/*.json`, named on `<html data-i18n-title="..." data-i18n-description="...">`; keep the two in step.
- **Link previews** use the Open Graph tags (`og:`) and `twitter:card` in the `<head>`, with the full-size portrait as the image.
- **Structured data** (schema.org): the JSON-LD block in `index.html` describes the site and you (your name with and without the accent, job, affiliation, profiles); update it when those change. `publications.html` describes its papers itself, from the list.
- **A new page** needs its own `<link rel="canonical">` and `og:` tags, and its address in `PAGES` in `tools/build.py`.
- **Removed pages** answer with `404.html`. It is marked `noindex`, and so is a post that does not exist.

## Deploy

Push to `main`. GitHub Pages publishes the site within a minute or two.

On each push, a check (`.github/workflows/check.yml`) runs `tools/build.py` and fails if that changes anything, that is, if it was not run after a post changed. GitHub emails you when it fails; the site is published anyway, so run the script and push again.

## Credits

Fonts: [Atkinson Hyperlegible](https://www.brailleinstitute.org/freefont/) and [Fira Code](https://github.com/tonsky/FiraCode); on the project pages, [Google Sans](https://fonts.google.com/specimen/Google+Sans) and [Noto Sans](https://fonts.google.com/noto/specimen/Noto+Sans), with the layout of the [Nerfies](https://nerfies.github.io) page. Icons: [Bootstrap Icons](https://icons.getbootstrap.com/). Markdown: [marked](https://marked.js.org/). Maths: [MathJax](https://www.mathjax.org/).
