# AGENTS.md

Instructions for coding agents working in this repository.

## Overview

Static interactive site tracing one token (`a` in `"The hedgehog curled up into a"`) through GPT-2 small (124M parameters). Built with plain HTML, CSS, JavaScript, Canvas 2D, and a single Python build script. No bundler or frontend framework.

## Source of truth

- Edit `src/` to change layout, copy, styles, charts, or poster drawing code.
- Edit `data/` only by re-running scripts in `experiments/`.
- Never hand-edit `dist/index.html`. Rebuild it with `python3 src/build.py`.

## Key files

- `src/build.py`: Assembles `dist/index.html` from `src/` templates and `data/` JSON files, sharing `data.min.json` once via `window.__TOKEN_DATA__`.
- `src/page.template.html`: Main page shell, CSS tokens, SEO metadata, sticky panels, and SVG arrow connector logic.
- `src/poster.template.html`: Plate 1 Canvas 2D drawing engine (`1200x1800` logical units).
- `src/anim.js`: Plate 1 progressive reveal animation, Skip/Replay controls, and minimum `2x` integer canvas scaling.
- `src/p2.js`: Plate 2 Canvas 2D drawing engine (`1200x1940` logical units, rendered offline into `dist/plate2.webp`).
- `src/suite.part.html`: 292 minimal-pair activation patching line chart (including `up + into + a` joint patching), heatmap, and detail panel.
- `src/explorer.part.html`: 12-block attention, zero-ablation, logit lens, patching, and sparse autoencoder inspector.
- `src/regions.json`: Hover/tap bounding boxes (`[x, y, w, h]`), WebP crop paths, and panel explanations for both posters.
- `DESIGN.md`: Visual tokens, palette roles, typography, and layout rules.

## Build and verify

1. Rebuild the site: `python3 src/build.py`
2. Preview locally: open `dist/index.html` directly, or run `python3 -m http.server 8080 -d dist`.
3. If you change `src/poster.template.html`, `src/p2.js`, or `src/regions.json` boxes, re-render `dist/poster.webp`, `dist/plate2.webp`, `dist/og.jpg`, and `dist/crops/*.webp` from 3x headless Chrome captures so raster crops match the live canvas.
4. Before finishing any UI edit, check desktop and mobile layouts in headless Chrome and verify `document.title` stays `"The life of a token | Inside GPT-2 small"`, all WebP assets load, and zero unresolved `__PLACEHOLDER__` tokens remain in `dist/index.html`.

## Conventions

- Follow `DESIGN.md` (Botanical Ink and Ochre palette, flat paper surfaces, tabular numerals).
- Keep all prose plain and direct: short sentences, no em dashes, no filler, and honest methodological caveats (probability recovery vs. logit difference, zero-ablation vs. resample ablation, noisy Neuronpedia labels).
- Keep `dist/` deploy-ready for Cloudflare Workers (includes `_headers` and `robots.txt`).
