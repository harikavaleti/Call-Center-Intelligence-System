# =============================================================================
# Call Center Intelligence System - Makefile
# =============================================================================
# Usage:
#   make install       - Create venv and install all dependencies
#   make test          - Run unit + security tests (no API keys needed)
#   make test-integration - Run integration tests
#   make test-all      - Run all tests
#   make lint          - Check code quality with ruff
#   make format        - Auto-fix code style with ruff
#   make run           - Start the application
#   make clean         - Remove generated files
# =============================================================================

.PHONY: install test test-integration test-all lint format run clean

# Create virtual environment and install dependencies
install:
	python3 -m venv venv
	. venv/bin/activate && pip install --upgrade pip
	. venv/bin/activate && pip install -r requirements.txt
	. venv/bin/activate && pip install -e ".[dev]"
	@echo ""
	@echo "✅ Installation complete!"
	@echo "   Activate with: source venv/bin/activate"
	@echo "   Copy .env:     cp .env.example .env"
	@echo "   Then run:      make run"

# Run unit + security tests (fast, no API keys needed)
test:
	. venv/bin/activate && python -m pytest tests/unit/ tests/security/ -v

# Run integration tests (may need mocked dependencies)
test-integration:
	. venv/bin/activate && python -m pytest tests/integration/ -v

# Run ALL tests
test-all:
	. venv/bin/activate && python -m pytest tests/ -v

# Lint code with ruff
lint:
	. venv/bin/activate && python -m ruff check src/ tests/

# Auto-format code with ruff
format:
	. venv/bin/activate && python -m ruff check --fix src/ tests/
	. venv/bin/activate && python -m ruff format src/ tests/

# Start the application
run:
	. venv/bin/activate && python app.py

# Remove generated files
clean:
	rm -rf __pycache__ .pytest_cache .ruff_cache .mypy_cache htmlcov .coverage
	rm -rf build dist *.egg-info
	find . -type d -name __pycache__ -exec rm -rf {} + 2>/dev/null || true
	find . -type f -name "*.pyc" -delete 2>/dev/null || true
	@echo "✅ Cleaned up generated files"
