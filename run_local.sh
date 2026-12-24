#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")"
if [[ -x .venv/bin/python ]]; then
  LAB_PYTHON=.venv/bin/python
else
  echo 'Create a virtual environment and install requirements.txt first; see README.md.' >&2
  exit 1
fi
exec "$LAB_PYTHON" -m streamlit run app.py --server.address 127.0.0.1 --server.port "${ML_LAB_PORT:-8503}" --server.headless true
