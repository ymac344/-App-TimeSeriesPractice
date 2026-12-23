#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")"
if [[ -x .venv/bin/python ]]; then
  LAB_PYTHON=.venv/bin/python
else
  echo 'Install requirements.txt in .venv first; see README.md.' >&2
  exit 1
fi
exec "$LAB_PYTHON" -m streamlit run serve_model.py --server.address 127.0.0.1 --server.port "${ML_DESK_PORT:-8502}" --server.headless true
