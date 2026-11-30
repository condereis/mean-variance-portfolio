.PHONY: help clean lint test docs build
.DEFAULT_GOAL := help

help: ## show this help
	@grep -E '^[a-zA-Z_-]+:.*?## ' $(MAKEFILE_LIST) | awk 'BEGIN {FS = ":.*?## "}; {printf "%-10s %s\n", $$1, $$2}'

clean: ## remove build, test and Python artifacts
	rm -rf build/ dist/ .pytest_cache/ .coverage htmlcov/ docs/_build/
	find . -name '__pycache__' -prune -exec rm -rf {} +
	find . -name '*.egg-info' -prune -exec rm -rf {} +

lint: ## run all pre-commit hooks (ruff, formatting, file checks)
	uvx pre-commit run --all-files

test: ## run the test suite
	uv run pytest

docs: ## build the Sphinx HTML documentation
	uv run --group docs sphinx-build -b html docs docs/_build/html

build: clean ## build sdist and wheel into dist/
	uv build
