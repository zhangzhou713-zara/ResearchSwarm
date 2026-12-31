#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
PORT="${1:-8501}"

if [ -x "$REPO_ROOT/.venv/bin/streamlit" ]; then
  STREAMLIT_BIN="$REPO_ROOT/.venv/bin/streamlit"
elif [ -x "$SCRIPT_DIR/.venv/bin/streamlit" ]; then
  STREAMLIT_BIN="$SCRIPT_DIR/.venv/bin/streamlit"
elif command -v streamlit >/dev/null 2>&1; then
  STREAMLIT_BIN="$(command -v streamlit)"
else
  echo "Error: streamlit not found. Run ./scripts/install.sh first." >&2
  exit 1
fi

cd "$SCRIPT_DIR"
exec "$STREAMLIT_BIN" run "$SCRIPT_DIR/app.py" \
  --server.address 127.0.0.1 \
  --server.port "$PORT" \
  --server.headless true \
  --browser.gatherUsageStats false
