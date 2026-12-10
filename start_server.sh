#!/bin/bash
# Start the backend server
DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$DIR"
ENABLE_STT="false"
REMAINING_ARGS=()

for arg in "$@"; do
    case "$arg" in
        --with-stt|--enable-stt|--stt)
            ENABLE_STT="true"
            ;;
        *)
            REMAINING_ARGS+=("$arg")
            ;;
    esac
done

export ENABLE_STT
uv run uvicorn backend.api.main:app --host 0.0.0.0 --port 8000 "${REMAINING_ARGS[@]}"

