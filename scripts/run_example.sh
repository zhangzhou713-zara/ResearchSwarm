#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
MODE="${1:-deterministic}"
CYCLE_ID="${2:-example_sphere_cycle_001}"

if [ -x "${REPO_ROOT}/.venv/bin/python" ]; then
  PY_BIN="${REPO_ROOT}/.venv/bin/python"
elif [ -x "${REPO_ROOT}/research_monitor/.venv/bin/python" ]; then
  PY_BIN="${REPO_ROOT}/research_monitor/.venv/bin/python"
else
  PY_BIN="$(command -v python3)"
fi

cd "${REPO_ROOT}"

echo "=== Running Reproducible Multi-Agent Optimization Example ==="
echo "Mode     : ${MODE} (deterministic | agy-hybrid)"
echo "Cycle ID : ${CYCLE_ID}"
echo ""

"${PY_BIN}" -m research_system.cli run-cycle --mode "${MODE}" --cycle-id "${CYCLE_ID}"

echo ""
echo "Artifacts written to: ${REPO_ROOT}/research_system/data/artifacts/${CYCLE_ID}/"
echo "  - analysis_report.md"
echo "  - reviewer_audit.json"
echo "  - cycle_synthesis.json"
echo "  - convergence_chart.svg"
