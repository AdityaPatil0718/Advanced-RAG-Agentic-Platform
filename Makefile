.PHONY: install install-dev lint typecheck test test-unit test-integration run-api run-ui clean

# Installation
install:
	pip install -r requirements/base.txt

install-dev: install
	pip install -r requirements/dev.txt

install-all: install-dev
	pip install -r requirements/prod.txt

# Linting & type checking
lint:
	ruff check src/ api/ ui/ tests/

typecheck:
	mypy src/ --ignore-missing-imports

# Testing
test:
	pytest tests/ -v --cov=src --cov-report=term

test-unit:
	pytest tests/unit/ -v --cov=src --cov-report=term

test-integration:
	pytest tests/integration/ -v --timeout=120

# Running
run-api:
	uvicorn api.main:app --host 0.0.0.0 --port 8000 --reload

run-ui:
	streamlit run ui/app.py

# Cleanup
clean:
	rm -rf chroma_db/ temp/ data/uploads/
	rm -rf .pytest_cache/ __pycache__/ */__pycache__/ */*/__pycache__/
	rm -rf *.egg-info/ .coverage coverage.xml
	find . -type d -name "__pycache__" -exec rm -rf {} + 2>/dev/null || true
