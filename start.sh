#!/bin/sh
# Mac and Linux:  ./start.sh   The first run installs what is needed.
cd "$(dirname "$0")" || exit 1
if [ ! -x .venv/bin/python ]; then
  PY=""
  for p in python3.12 python3.13 python3.11 python3.10 python3; do
    if command -v "$p" >/dev/null 2>&1 && "$p" -c 'import sys; sys.exit(sys.version_info < (3, 10))'; then PY=$p; break; fi
  done
  [ -n "$PY" ] || { echo "Python 3.10 or newer is needed. Get it from https://www.python.org/downloads and run this again."; exit 1; }
  echo "Setting up for the first time. This takes a few minutes."
  "$PY" -m venv .venv || exit 1
fi
.venv/bin/python -c "import fastapi, onnxruntime, cv2, scipy, multipart" 2>/dev/null || .venv/bin/python -m pip install -q -r requirements.txt || exit 1
exec .venv/bin/python run.py "$@"
