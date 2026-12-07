#!/bin/bash
# Double-click to start SafeSpace (backend + dashboard), then open the browser.
cd "$(dirname "$0")"
# Load secrets (SAFESPACE_API_KEY etc.) from .env if present
if [[ -f .env ]]; then set -a; source .env; set +a; fi
"./.venv/bin/uvicorn" main:app --host 127.0.0.1 --port 8000 &
BACK=$!
trap 'kill $BACK 2>/dev/null' EXIT
(sleep 8 && open http://localhost:3000) &
cd frontend && npm run dev
