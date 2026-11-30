PYTHON ?= python
KERNEL ?= python3
NOTEBOOKS := $(sort $(wildcard notebooks/0*.ipynb))

.PHONY: help install data test lint notebooks reports all clean

help:            ## show available targets
	@grep -E '^[a-z]+:.*##' $(MAKEFILE_LIST) | awk -F':.*## ' '{printf "  %-10s %s\n", $$1, $$2}'

install:         ## install project dependencies
	$(PYTHON) -m pip install -r requirements.txt pytest ruff

data:            ## rebuild data/processed from data/raw
	$(PYTHON) -m src.cleaning

test:            ## run the test suite
	$(PYTHON) -m pytest -q

lint:            ## static checks
	$(PYTHON) -m ruff check src tests

notebooks:       ## re-execute every notebook in order (refreshes figures, metrics and models)
	cd notebooks && for nb in $(notdir $(NOTEBOOKS)); do \
		$(PYTHON) -m jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=1800 --ExecutePreprocessor.kernel_name=$(KERNEL) $$nb || exit 1; \
	done

reports:         ## export every notebook to HTML in reports/
	for nb in $(NOTEBOOKS); do \
		$(PYTHON) -m jupyter nbconvert --to html $$nb --output-dir reports --output $$(basename $$nb .ipynb)_report; \
	done

all: data notebooks reports lint test   ## full rebuild + checks

clean:           ## remove caches
	find . -name __pycache__ -prune -exec rm -rf {} + ; rm -rf .pytest_cache .ruff_cache
