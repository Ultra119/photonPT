#!/usr/bin/env bash
set -eu
here=$(cd "$(dirname "$0")" && pwd)
repo=$(cd "$here/../.." && pwd)
if [[ -n "${PHOTON_PYTHON:-}" ]]; then
    python=$PHOTON_PYTHON
elif [[ -x "$repo/venv/bin/python" ]]; then
    python="$repo/venv/bin/python"
elif [[ -x "$HOME/.cache/photon-offline/bin/python" ]]; then
    python="$HOME/.cache/photon-offline/bin/python"
else
    python=python3
fi
if ! "$python" -c 'import moderngl, numpy, png' 2>/dev/null; then
    echo "Missing offline renderer dependencies. See docs/testing/offline.md." >&2
    exit 1
fi
export LP_NUM_THREADS=${LP_NUM_THREADS:-8}
exec "$python" -B "$here" "$@"
