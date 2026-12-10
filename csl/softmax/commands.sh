#!/usr/bin/env bash
# Compile and run two-pass softmax on the SDK simulator.
#   ./commands.sh [ph] [pw] [Mt] [Nt] [arch]
set -euo pipefail
cd "$(dirname "$0")"

PH=${1:-2}; PW=${2:-4}; MT=${3:-16}; NT=${4:-32}; ARCH=${5:-wse2}
OUT=out_${PH}x${PW}_${MT}x${NT}

cslc --arch="$ARCH" ./layout.csl \
  --fabric-dims=$((PW + 7)),$((PH + 2)) --fabric-offsets=4,1 \
  --params=kernel_w:${PW},kernel_h:${PH},Mt:${MT},Nt:${NT} \
  --memcpy --channels=1 -o "$OUT"

cs_python run.py --name "$OUT" --ph "$PH" --pw "$PW" --Mt "$MT" --Nt "$NT" \
  --record ../../results/measured/measured.csv
