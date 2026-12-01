# DPC project page

Static site for "Denoising Predictive Coding: End-to-End Generative World Models", served by GitHub Pages from the `gh-pages` branch. The code release goes on `main`.

- `index.html`: the page. Sections are marked by their `id` (`rollouts`, `settings`, `motivation`, `method`, `results`, `futures`, `bib`).
- `css/site.css`, `js/*.js`: shared style and scripts. A new feature adds its own `css/<feature>.css` and `js/<feature>.js`.
- `assets/fonts`, `assets/fig` (paper figures as SVG), `assets/img`, `assets/video`.

There is no build step. Use relative URLs only, because the page is served under a subpath. Open `index.html` in a browser, or run `python3 -m http.server` in this folder.

