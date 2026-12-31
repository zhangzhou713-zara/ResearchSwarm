#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
PORT="${1:-8501}"
WORKERS="${2:-2}"

if [ -x "${REPO_ROOT}/.venv/bin/python" ]; then
  PY_BIN="${REPO_ROOT}/.venv/bin/python"
elif [ -x "${REPO_ROOT}/research_monitor/.venv/bin/python" ]; then
  PY_BIN="${REPO_ROOT}/research_monitor/.venv/bin/python"
else
  PY_BIN="$(command -v python3)"
fi

cd "${REPO_ROOT}"
mkdir -p "${REPO_ROOT}/research_monitor/data"

echo "[1/3] Checking ResearchSwarm Web Monitor on http://127.0.0.1:${PORT}..."
if lsof -i :"${PORT}" -sTCP:LISTEN >/dev/null 2>&1; then
  echo "  -> Already listening on http://127.0.0.1:${PORT}"
else
  echo "  -> Launching Streamlit dashboard on http://127.0.0.1:${PORT}..."
  nohup bash "${REPO_ROOT}/research_monitor/start_monitor.sh" "${PORT}" \
    > "${REPO_ROOT}/research_monitor/data/streamlit_server.log" 2>&1 &
  sleep 2
fi

if command -v tmux >/dev/null 2>&1; then
  echo "[2/3] Starting ${WORKERS} independent tmux Worker(s) (default cap: 2)..."
  "${PY_BIN}" -m research_system.hybrid_cli start-workers --count "${WORKERS}"
else
  echo "[2/3] tmux not installed; skipping tmux Worker startup."
fi

echo "[3/3] Refreshing Antigravity account quota snapshot (if authenticated)..."
"${PY_BIN}" -m research_system.hybrid_cli quota >/dev/null 2>&1 || true

echo ""
echo "==================================================================="
echo "ResearchSwarm Ready"
echo "  Web Monitor : http://localhost:${PORT}"
echo "  Inspect tmux: tmux attach -t ai_research_workers"
echo "  Dispatch NL : ${PY_BIN} -m research_system.hybrid_cli dispatch \"<your research goal>\" --wait"
echo "  Stop Workers: ${PY_BIN} -m research_system.hybrid_cli stop-all"
echo "==================================================================="
