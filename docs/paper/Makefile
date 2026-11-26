PAPER := worlddb
BIB   := references

# Preferred: tectonic (single-binary, fetches packages on demand).
# Fallback: pdflatex + bibtex.
TECTONIC := $(shell command -v tectonic 2>/dev/null)
PDFLATEX := $(shell command -v pdflatex 2>/dev/null)

all: $(PAPER).pdf

$(PAPER).pdf: $(PAPER).tex $(BIB).bib
ifneq ($(TECTONIC),)
	tectonic --keep-intermediates --keep-logs $(PAPER).tex
else ifneq ($(PDFLATEX),)
	pdflatex -interaction=nonstopmode $(PAPER).tex
	bibtex $(PAPER)
	pdflatex -interaction=nonstopmode $(PAPER).tex
	pdflatex -interaction=nonstopmode $(PAPER).tex
else
	@echo "No LaTeX compiler found. Options:"
	@echo "  1. Install tectonic:  cargo install tectonic"
	@echo "  2. Install TeX Live:  https://www.tug.org/texlive/"
	@echo "  3. Upload worlddb.tex + references.bib to https://www.overleaf.com"
	@exit 1
endif

arxiv: clean
	mkdir -p arxiv-submission
	cp $(PAPER).tex $(BIB).bib arxiv-submission/
	cd arxiv-submission && tar -czf ../$(PAPER)-arxiv.tar.gz $(PAPER).tex $(BIB).bib
	@echo "arXiv submission package: $(PAPER)-arxiv.tar.gz"
	@echo "Upload at: https://arxiv.org/submit"

clean:
	rm -f *.aux *.bbl *.blg *.log *.out *.toc *.fdb_latexmk *.fls *.synctex.gz
	rm -rf arxiv-submission

.PHONY: all arxiv clean
