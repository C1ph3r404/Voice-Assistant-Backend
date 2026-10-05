#!/bin/bash
# Start the backend server
DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$DIR"
uv run uvicorn backend.api.main:app --host 0.0.0.0 --port 8000

