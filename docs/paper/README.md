# Paper — arXiv-ready LaTeX source

This directory holds the LaTeX sources for the WorldDB paper.

## Files

| File | Purpose |
|---|---|
| `worlddb.tex`     | Main LaTeX source (single-file; no custom `.sty` required) |
| `references.bib`  | BibTeX bibliography (17 entries) |
| `worlddb.md`      | Markdown twin of the paper (human-readable; GitHub renders it) |
| `Makefile`        | Build + arXiv-packaging rules |

## Building the PDF locally

Pick whichever LaTeX distribution you have:

```bash
# option 1: tectonic (single binary, auto-fetches packages)
cargo install tectonic
cd docs/paper && make

# option 2: TeX Live / MiKTeX
cd docs/paper && make   # runs pdflatex + bibtex + pdflatex x2

# option 3: Overleaf (no local install)
#   upload worlddb.tex + references.bib to a blank project
#   set main file to worlddb.tex; build.
```

## Packaging for arXiv

```bash
cd docs/paper && make arxiv
# -> produces worlddb-arxiv.tar.gz with worlddb.tex + references.bib
```

Upload the tarball at https://arxiv.org/submit. arXiv will compile the PDF
on their side. The paper uses only standard LaTeX packages
(`geometry`, `amsmath`, `booktabs`, `hyperref`, `authblk`, `titlesec`,
`fancyhdr`) — no custom class files needed.

## Citing

```bibtex
@misc{ganesan2026worlddb,
  author        = {Ganesan, Harish Santhanalakshmi},
  title         = {{WorldDB: A Vector Graph-of-Worlds Memory Engine with
                   Ontology-Aware Write-Time Reconciliation}},
  year          = {2026},
  eprint        = {TBD},
  archivePrefix = {arXiv},
  primaryClass  = {cs.AI}
}
```

## Results summary

LongMemEval-s (500 Q, Claude Opus 4.7 answerer, Claude Sonnet 4.6 judge):

| Metric | WorldDB | Hydra DB (prior SOTA) | Delta |
|---|---|---|---|
| Overall accuracy | **96.40%** | 90.79% | +5.61 pp |
| Task-averaged | **97.11%** | 93.66% | +3.45 pp |
| Multi-session | **92.48%** | 76.69% | +15.79 pp |
