---
paths:
  - "docs/**"
  - "packages/*/docs/**"
  - "README.md"
  - "mkdocs.yml"
---

# Docs

## Documentation

The docs are built by two tools into one site (`docs/README.md` explains the split): mystmd builds the guides, tutorials, design pages and executed notebooks from `docs/myst.yml`, and Zensical + mkdocstrings builds the API reference from `mkdocs.yml` into `/reference/`. mystmd is a Node CLI (`npm install -g mystmd`).

- **Build and check**: `uv run poe docs` builds both halves into `public/` and fails on any broken link, including links between the halves.
- **Preview**: `uv run poe docs-serve` builds, then serves `public/` at http://127.0.0.1:8000.
- **CI**: `docs.yml` runs the same build on every pull request, and `pages.yml` deploys `public/` through GitHub Actions on every push to `main`.
- **The table of contents** is the `toc` in `docs/myst.yml`; a page missing from it is not built, and each entry's `title` is its nav label. Page URLs are flat (from the file name).
- **Prose is MyST Markdown**: `:::{note}` directives rather than `!!! note`, `::::{tab-set}` rather than `=== "…"`, `(label)=` before a heading to link to it, and API links as ``[`Sequential`](xref:api#pipekit_ops.Sequential)`` or by the deployed `/reference/` URL. Never link to a file under `docs/api/` or to a page left out of the `toc`: mystmd would publish it as a raw download, and `build_docs.py` fails on it.

When writing docstrings, use **Google style** (enforced by `mkdocstrings` config).

Notebooks in `docs/` may be stored as `.ipynb` files or as `jupytext`-paired `.py` files.

## Notebooks

Example notebooks live in `docs/notebooks/` as executed `.ipynb` files: write the source in jupytext percent format, convert and execute it, commit the `.ipynb` with its outputs and delete the `.py`. mystmd renders the committed outputs without running them. Figures render inline with `plt.show()`; don't use `savefig` or commit PNG files. The full standards are in [`.github/instructions/docs-examples.instructions.md`](../../.github/instructions/docs-examples.instructions.md).

List a new notebook in the `toc` of `docs/myst.yml` under the part and chapter it covers in `docs/tutorials.md`, with the row's number in its `title`.
