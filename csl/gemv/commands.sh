#!/usr/bin/env bash
# Compile and run the GEMV kernel on the SDK simulator.
#   ./commands.sh [ph] [pw] [Mt] [Nt] [arch]
# Example sweep (records cycles for calibration):
#   for pw in 1 2 4 8; do ./commands.sh 4 $pw 32 32; done
set -euo pipefail
cd "$(dirname "$0")"

PH=${1:-4}; PW=${2:-4}; MT=${3:-32}; NT=${4:-32}; ARCH=${5:-wse2}
OUT=out_${PH}x${PW}_${MT}x${NT}

# The fabric must be larger than the kernel to leave room for memcpy
# infrastructure: +7 columns and +2 rows, offset (4, 1).
cslc --arch="$ARCH" ./layout.csl \
  --fabric-dims=$((PW + 7)),$((PH + 2)) --fabric-offsets=4,1 \
  --params=kernel_w:${PW},kernel_h:${PH},Mt:${MT},Nt:${NT} \
  --memcpy --channels=1 -o "$OUT"

cs_python run.py --name "$OUT" --ph "$PH" --pw "$PW" --Mt "$MT" --Nt "$NT" \
  --record ../../results/measured/measured.csv
