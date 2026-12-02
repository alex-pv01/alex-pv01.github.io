# alex-pv01.github.io

Personal academic website of Àlex Pujol Vidal, PhD student at the Visual Analysis and Perception Lab, Aalborg University: <https://alex-pv01.github.io>.

It is a static site with plain HTML, CSS and JavaScript and no build step. GitHub Pages serves the `main` branch as is. The interface is available in English, Catalan and Danish, with light and dark themes.

## Structure

| Path | What it is |
| --- | --- |
| `index.html` | Home: name, photo, short abstract, links |
| `about.html` | Background and research focus |
| `publications.html` | Peer-reviewed publications |
| `thoughts.html` | Blog index, built in the browser from `thoughts/posts.json` |
| `thoughts/post.html` | Renders one Markdown post: `post.html?md=<file>.md` |
| `thoughts/*.md` | Blog posts |
| `translations/{en,cat,dk}.json` | Interface text in each language |
| `js/language.js` | Language switcher, applies `translations/*.json` |
| `js/theme.js` | Light/dark theme, follows the system setting until toggled |
| `js/mobile-menu.js` | Menu button for the theme and language controls on small screens |
| `js/motif.js` | The animated background (see below) |
| `styles.css` | All shared styles; colours are CSS variables at the top |
| `fonts/` | Computer Modern (CMU Serif) for headings, under the SIL Open Font License |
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

   `date` is shown as written and used to sort posts (newest first), so use a format JavaScript's `Date` can parse. `tags` must sit on one line, in brackets.

2. Add the file name to `thoughts/posts.json`:

   ```json
   ["<slug>.md"]
   ```

What the renderer supports:

- **Markdown**, GitHub-flavoured, through [marked](https://marked.js.org/). A single line break is kept as a line break.
- **Maths**, through [MathJax](https://www.mathjax.org/): `$...$` inline, `$$...$$` or `\begin{equation}...\end{equation}` for display, numbered equations with `\label` / `\eqref`.
- **Margin notes**: `<p class="note">...</p>` floats in the right margin on wide screens and turns into an inline note on narrow ones.
- **Contents**: every `##` and `###` heading appears in the table of contents on the left, which highlights the current section while scrolling.
- **Colour highlights**: `<span style="color: var(--highlight-first);">` (green), `--highlight-second` (orange), `--highlight-third` (blue).
- **Figures**: put images in `thoughts/assets/` and reference them as `assets/<file>`. Raw HTML such as `<figure>` and `<figcaption>` passes through.

Posts are written in one language; only the interface around them is translated.

## Add a publication

Edit the list in `publications.html`. Each entry is one `<li>` with the title linked to the paper, the authors linked to their ORCID, and the venue with optional `[Code]` link. This page is not translated.

## Translations

Any element with `data-i18n="section.key"` gets its text from `translations/<lang>.json`. Add `data-i18n-html` when the translation contains HTML such as links. The text written in the HTML is the English fallback shown before the translations load. A new key has to be added to all three JSON files.

Content added by JavaScript after the page loads can be translated with `window.i18n.apply(element)`.

## Deploy

Push to `main`. GitHub Pages publishes the site within a minute or two.

## Credits

Fonts: [Atkinson Hyperlegible](https://www.brailleinstitute.org/freefont/) and [Fira Code](https://github.com/tonsky/FiraCode). Icons: [Bootstrap Icons](https://icons.getbootstrap.com/). Markdown: [marked](https://marked.js.org/). Maths: [MathJax](https://www.mathjax.org/).
