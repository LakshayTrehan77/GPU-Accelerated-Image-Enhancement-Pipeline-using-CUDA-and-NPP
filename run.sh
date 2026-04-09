#!/usr/bin/env bash
# run.sh — build and run the GPU Image Enhancement Pipeline
# Usage: ./run.sh [equalize|stretch|all]

set -e

BIN=./bin/gpuEnhance
INPUT=data/input
OUTPUT=data/output
MODE=${1:-equalize}   # first arg sets mode, default: equalize

# Generate test data if input dir is empty
if [ ! "$(ls -A $INPUT 2>/dev/null)" ]; then
  echo "[run.sh] Generating test images..."
  python3 scripts/generate_images.py --count 150 --outdir $INPUT
fi

# Build if needed
if [ ! -f "$BIN" ]; then
  echo "[run.sh] Building..."
  make
fi

mkdir -p $OUTPUT

echo "[run.sh] Executing: $BIN --input=$INPUT --output=$OUTPUT --mode=$MODE"
$BIN --input=$INPUT --output=$OUTPUT --mode=$MODE
