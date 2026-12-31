#!/bin/bash
set -eu
cd "$(dirname "$0")"
if [ ! -x .venv/bin/python ]; then
  py="${PYTHON:-python3}"
  "$py" -c 'import sys; assert sys.version_info >= (3,11), "Use Python 3.11 or newer"'
  "$py" -m venv .venv
fi
p=.venv/bin/python
if ! cmp -s requirements.txt .venv/installed.txt; then
  "$p" -m pip install -r requirements.txt
  cp requirements.txt .venv/installed.txt
fi
case "${1:-dashboard}" in
  test) exec "$p" -m unittest discover -v ;;
  api) exec "$p" -m uvicorn api:app --host 127.0.0.1 ;;
  dashboard)
    if ! ollama show "${LOCAL_MODEL:-llama3.2:1b}" >/dev/null 2>&1; then
      echo "Open Ollama and check your local model before running a question."
    fi
    exec "$p" -m streamlit run dashboard.py --server.address=127.0.0.1 ;;
  *) echo 'Use bash start.sh [dashboard|test|api]'; exit 2 ;;
esac
