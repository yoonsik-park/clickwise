.PHONY: lint type prompts test check

lint:
	ruff check .
	ruff format --check .

type:
	mypy

prompts:
	python docs/build_prompts.py --check

test:
	pytest

check: lint type prompts test
