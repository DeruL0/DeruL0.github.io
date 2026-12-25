# Self Profile

Personal site at [derulo.dev](https://derulo.dev), built by GitHub Pages (Jekyll) from `master`.

## Where things live

| Change | Edit |
|---|---|
| Papers | `_data/publications.yml` |
| Projects, coursework | `_data/projects.yml` |
| Octree viewer: numbers, charts, labels | `_data/octree.yml` |
| Work, education, awards, logos | `_data/experience.yml` |
| Home page text (lead, research focus) | `_data/profile.yml` |
| Menu, headings, button text | `_data/ui.yml` |
| Blog posts | `_posts/YYYY-MM-DD-slug.md` (template in `_drafts/`) |
| Look | `static/css/site.css` (the only stylesheet) |

A field is either one value for every language, or `{ en: …, zh: …, ja: … }`.
`featured: true` puts a paper on the home page; papers sit in pairs. Give each a unique `id` for
direct links, and a `cover`: a crop without small print (the full figure opens on click). Two projects are written into
`index.html` by `id`: `octree-ct` (see Octree viewer) and `projection-to-mesh`, a draggable
picture made of `static/picture/hero-xray.webp` and `hero-mesh.webp` (same size and framing).
Work experience is on /experience/ only. The Blog menu appears after the first post is published.

Projects with a `viewer` share one sideways row at the top of /projects/ (`static/js/slides.js`); the rest are listed below it.

## Octree viewer

The project marked `viewer: octree` shows `_includes/octree.html` instead of a picture. The page first shows stills; once
it is used it downloads the stored reconstruction (`static/octree/2mb.bin`, or `8mb.bin` when chosen); `static/js/octree-worker.js` decodes it and
evaluates every slice, `static/js/octree.js` handles the controls. For newer runs, `tools/export_octree.py` rewrites the
files; another scan also needs its grid size (`VOXELS` in the worker) and the shown box (in the tool). Then update `_data/octree.yml` and redraw the stills `static/octree/poster.webp`, `poster-recon.webp`, `scan.webp`, `recon.webp` and `cells.webp` (2 MB file, start slice and box).
The home page shows those stills and downloads the 2 MB file only when its slice slider is used.

## Mesh viewer

The project marked `viewer: mesh` shows `_includes/mesh.html`: a recorded fit of the Rocker Arm. The page only shows four
stills of its first step (`static/mesh/main.webp`, `scan`, `mesh`, `diff`); pressing Start loads `rocker.bin.gz` and
`rocker.webp` (written by `tools/export_mesh.py`) and `static/js/mesh.js` draws them with WebGL. Text: `_data/mesh.yml`.

## CTGS viewer

The project marked `viewer: ctgs` shows `_includes/ctgs.html`: a Gaussian scene that a plane cuts open. The page first shows
four stills of the start position (`static/ctgs/main.webp`, `scan`, `recon`, `diff`); the button loads `scene.bin.gz` and
`slices-*.webp` (written by `tools/export_ctgs.py`) and `static/js/ctgs.js` draws them with WebGL. Text and numbers: `_data/ctgs.yml`.

## Languages

Every translation is in the page; `<html data-show>` decides which one shows.
The choice is saved in `localStorage` and applied before first paint (`_layouts/default.html`),
buttons are handled by `static/js/lang.js`. A post with `lang:` in its front matter keeps that language.

## Design rules

- Laid out like a small studio's site: a mono label over each section, large regular-weight serif for
  the name and titles, figures in white frames, a dark footer band. Frame 64rem; posts read at 44rem.
- One accent colour, for links only. Hairlines instead of shadows.
- Motion (`static/js/motion.js`): the line in a split picture sweeps to the middle once; blocks marked
  `data-reveal` rise once as they scroll in. Only off-screen blocks are hidden first, so nothing painted
  ever blinks. Nothing loops, and none of it runs under reduced motion.
- Every colour, size and gap is a token at the top of `site.css`; change tokens, not components.
- Serif for Latin headings; CJK always uses the sans stack (Japanese gets its own via `:lang(ja)`), so every
  `font-family` names `var(--cjk)` after the Latin stack, mono included, or Windows falls back to SimSun.
- Logos are drawn on white: greyscale plus `mix-blend-mode: multiply` lets them sit on the page colour.
