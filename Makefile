.PHONY: sync format lint typecheck test check ci

sync:
	uv sync

format:
	uv run ruff format src tests

lint:
	uv run ruff check src tests

typecheck:
	uv run mypy src

test:
	uv run pytest -q

check: lint typecheck test
	uv run ruff format --check src tests

# CI entry point; same gate as `make check`.
ci: check
