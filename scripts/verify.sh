#!/bin/bash
# Run before every commit: lint, then every test (numbers on the page, API contract, forecasts).
set -euo pipefail
cd "$(dirname "$0")/.."
uvx -q ruff@0.17.8 check .
"${PYTHON:-.venv/bin/python}" -m pytest -q tests
