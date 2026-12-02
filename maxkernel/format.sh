#!/bin/bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

echo "Applying formatting to maxkernel/..."
ruff format .

echo "Applying lint fixes to maxkernel/..."
ruff check --fix .

echo "Formatting and fixes complete!"
