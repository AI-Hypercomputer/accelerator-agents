#!/bin/bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

echo "Running ruff check on maxkernel/..."
ruff check .

echo "Running ruff format check on maxkernel/..."
ruff format --check .

echo "Linting passed!"
