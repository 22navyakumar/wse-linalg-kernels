#!/usr/bin/env bash
# Compile and run SUMMA GEMM on the SDK simulator.
#   ./commands.sh [P] [Mt] [Kt] [Nt] [kb] [nbuf] [arch]
# Panel-width study:  for kb in 2 4 8 16; do ./commands.sh 4 16 16 16 $kb 2; done
set -euo pipefail
cd "$(dirname "$0")"

P=${1:-4}; MT=${2:-16}; KT=${3:-16}; NT=${4:-16}; KB=${5:-4}; NBUF=${6:-2}
ARCH=${7:-wse2}
if (( KT % KB )); then echo "kb must divide Kt" >&2; exit 1; fi
OUT=out_P${P}_${MT}x${KT}x${NT}_kb${KB}_nb${NBUF}

cslc --arch="$ARCH" ./layout.csl \
  --fabric-dims=$((P + 7)),$((P + 2)) --fabric-offsets=4,1 \
  --params=P:${P},Mt:${MT},Kt:${KT},Nt:${NT},kb:${KB},nbuf:${NBUF} \
  --memcpy --channels=1 -o "$OUT"

cs_python run.py --name "$OUT" --P "$P" --Mt "$MT" --Kt "$KT" --Nt "$NT" \
  --kb "$KB" --nbuf "$NBUF" --record ../../results/measured/measured.csv
