#!/usr/bin/env bash
# Run a training job list across GPUs (one independent process per GPU). See scripts/run_matrix.py.
set -euo pipefail
cd "$(dirname "$0")/.."
exec "${PYTHON:-python}" scripts/run_matrix.py "$@"
