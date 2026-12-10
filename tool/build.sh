#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

CXX="${CXX:-g++}"
CXXFLAGS=(-std=c++20 -O3 -pthread -fopenmp -Wall -Wextra -Wno-unused-parameter -fno-math-errno)

"$CXX" "${CXXFLAGS[@]}" \
    -I"$SCRIPT_DIR/src" \
    "$SCRIPT_DIR/src/main.cpp" \
    -o "$SCRIPT_DIR/chronoclade_engine"
