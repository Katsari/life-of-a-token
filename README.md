# The life of a token

An interactive visualization tracing one token through GPT-2 small (124M parameters), drawn in pencil from its real activations, attention weights, patching experiments, and sparse autoencoder features.

## What is inside

1. **Forward pass (Plate 1):** Live animated pencil canvas following `a` in `"The hedgehog curled up into a"` through 12 blocks (tokenization, 768-dim residual stream, 144 attention heads, attention sinks on `The`, MLP firing rates, logit lens, and final probability split to `ball` at 64.2%).
2. **Tracing "curled" (Plate 2):** Activation patching, single-head patching, single-head zero-ablation, and sparse autoencoder features on the `curled` vs. `walked` minimal pair.
3. **292 minimal-pair suite:** Patching results across 32 subjects and 10 replacement verbs, plus joint patching (`up + into + a`) showing how the verb signal spreads across three streams in blocks 4 to 7 before converging on `a`.
4. **Block inspector:** Interactive 1 to 12 block explorer with full 12x7 attention matrices, head zero-ablation impacts, logit lens readouts, single-token patching bars, and top Neuronpedia SAE features for every block.

## Project structure

- `dist/`: Deploy-ready static site for Cloudflare Workers (`index.html`, WebP posters and crops, `og.jpg`, `_headers`, `robots.txt`).
- `src/`: Page templates, Canvas 2D poster engines, interactive components, region metadata, and `build.py`.
- `data/`: Precomputed GPT-2 activations (`data.min.json`), interpretability grids (`interp.json`), 292-pair patching results (`suite.json`, `joint.json`), and all 12 SAE hooks (`sae-full.json`).
- `experiments/`: Python scripts (`PyTorch` + `transformers` + Joseph Bloom's GPT-2 SAEs, sharing model setup in `gpt2_common.py`) that generate the experiment outputs in `data/`, plus transcoder attribution checks in `experiments/attrib/`.
- `DESIGN.md`: Visual design system tokens and rules.
- `AGENTS.md`: Guide for AI coding agents working in this repo.

## Usage

Open `dist/index.html` directly in a browser, or serve `dist/` locally over HTTP:

```bash
python3 -m http.server 8080 -d dist
```

Rebuild `dist/index.html` after editing files in `src/` or `data/`:

```bash
python3 src/build.py
```

## Deploy to Cloudflare Workers

`wrangler.jsonc` serves `dist/` as static assets. Connect the repo in Cloudflare Workers and deploy with `npx wrangler deploy` (build command optional, or `python3 src/build.py`).

## Credits

- Model: [openai-community/gpt2](https://huggingface.co/openai-community/gpt2)
- Logit lens: nostalgebraist (2020)
- Attention sinks: Xiao et al. (2023)
- Sparse autoencoders: Joseph Bloom (`jbloom/GPT2-Small-SAEs-Reformatted`)
- Feature labels: [Neuronpedia](https://www.neuronpedia.org/gpt2-small)

## License

Licensed under the [MIT License](LICENSE).
