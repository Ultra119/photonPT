#!/usr/bin/env bash
set -eu
here=$(cd "$(dirname "$0")" && pwd)
python=${PHOTON_PYTHON:-"$HOME/.cache/photon-offline/bin/python"}
if [[ -z "${PHOTON_PYTHON:-}" && ! -x "$python" ]]; then
    python=python3
fi
if ! "$python" -c 'import moderngl, numpy, png' 2>/dev/null; then
    echo "Missing offline renderer dependencies. See docs/testing/offline.md." >&2
    exit 1
fi
export LP_NUM_THREADS=${LP_NUM_THREADS:-8}
exec "$python" -B "$here" "$@"
