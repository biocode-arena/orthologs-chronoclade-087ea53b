#!/usr/bin/env bash
set -euo pipefail

if [ "$#" -ne 3 ]; then
    echo "Usage: $0 <proteomes.tar> <out.tsv> <threads>" >&2
    exit 1
fi

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ENGINE="$SCRIPT_DIR/chronoclade_engine"

if [ ! -x "$ENGINE" ]; then
    "$SCRIPT_DIR/build.sh" >&2
fi

export OMP_NUM_THREADS="$3"
export OMP_DYNAMIC=FALSE
export OMP_MAX_ACTIVE_LEVELS=1
exec "$ENGINE" "$1" "$2" "$3"
