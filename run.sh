#!/usr/bin/env bash
set -e
cd "$(dirname "$0")"
[ -x .venv/bin/python ] || python3 -m venv .venv
if [ ! -f .venv/.installed ]; then
  ./.venv/bin/pip install --upgrade pip
  ./.venv/bin/pip install -r requirements.txt || ./.venv/bin/pip install -r requirements-lite.txt
  touch .venv/.installed
fi
( sleep 4; (open http://127.0.0.1:8000 || xdg-open http://127.0.0.1:8000) >/dev/null 2>&1 ) &
./.venv/bin/python -m uvicorn backend.app.main:app --host 127.0.0.1 --port 8000
