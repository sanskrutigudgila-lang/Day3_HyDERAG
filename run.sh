#!/usr/bin/env bash
# Usage: OPENROUTER_API_KEY=... ./run.sh   (or put it in .env)
cd "$(dirname "$0")"
exec python3 -m uvicorn app.main:app --host 0.0.0.0 --port "${PORT:-8010}"
