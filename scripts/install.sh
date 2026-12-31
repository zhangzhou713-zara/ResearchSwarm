#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-python3}"
VENV_DIR="${REPO_ROOT}/.venv"

echo "=== ResearchSwarm One-Click Installer ==="
echo "Repository root: ${REPO_ROOT}"

# 1. Check Python version >= 3.10
if ! command -v "${PYTHON_BIN}" >/dev/null 2>&1; then
  echo "Error: ${PYTHON_BIN} not found. Please install Python 3.10+." >&2
  exit 1
fi
"${PYTHON_BIN}" -c "import sys; assert sys.version_info >= (3, 10), f'Python 3.10+ required, got {sys.version}'"

# 2. Create virtual environment
if [ ! -d "${VENV_DIR}" ]; then
  echo "[1/3] Creating virtual environment at ${VENV_DIR}..."
  "${PYTHON_BIN}" -m venv "${VENV_DIR}"
else
  echo "[1/3] Reusing existing virtual environment at ${VENV_DIR}."
fi

# 3. Install minimal runtime dependencies
echo "[2/3] Installing ResearchSwarm Python dependencies..."
"${VENV_DIR}/bin/python" -m pip install --upgrade pip
"${VENV_DIR}/bin/python" -m pip install -r "${REPO_ROOT}/requirements.txt"

# 4. Check external tools (tmux & Antigravity CLI)
echo "[3/3] Checking optional external tools..."
if command -v tmux >/dev/null 2>&1; then
  echo "  [OK] tmux detected: $(tmux -V)"
else
  echo "  [WARN] tmux not found. Install tmux (e.g. 'brew install tmux' or 'sudo apt install tmux') for independent Worker terminals."
fi

if command -v agy >/dev/null 2>&1; then
  echo "  [OK] Antigravity CLI detected: $(agy --version 2>/dev/null || echo 'installed')"
  echo "       Run 'agy login' with your own Antigravity account before using live --mode agy-hybrid."
else
  echo "  [INFO] Antigravity CLI ('agy') not found in PATH."
  echo "         You can still run deterministic mode & automated tests immediately, or install 'agy' and run 'agy login'."
fi

echo ""
echo "Installation complete!"
echo "Next steps:"
echo "  1) Run tests       : ${VENV_DIR}/bin/python -m unittest discover -s tests -v"
echo "  2) Run demo example: bash scripts/run_example.sh deterministic"
echo "  3) Start full stack: bash scripts/start.sh"
