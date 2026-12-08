#!/usr/bin/env bash
# Downloads the three public data sources used in the study into data/raw.
# Each source is pinned to the commit used for the paper, so the numbers can
# be reproduced exactly. Change the commit hashes only on purpose.
set -euo pipefail
cd "$(dirname "$0")/../data/raw"

clone_pinned () {  # url dir commit
  if [ ! -d "$2" ]; then git clone -q "$1" "$2"; fi
  git -C "$2" fetch -q --depth 1 origin "$3" 2>/dev/null || true
  git -C "$2" checkout -q "$3"
}

# 1) Monthly commodity futures curves, Farag, Snudden & Upton (2024), CC BY 4.0
clone_pinned https://github.com/SSEconomics/commodity-spot-and-futures-data.git futures \
  "${FUTURES_COMMIT:-c5139cd640149c8d5809996abb20a22149c00605}"
mkdir -p futures_unzipped
unzip -o -q "futures/Futures Data.zip" -d futures_unzipped
unzip -o -q "futures/Spot Package.zip" -d futures_unzipped

# 2) Geopolitical Risk index, Caldara & Iacoviello (2022). The study uses the
#    pinned snapshot in data/external/data_gpr_export.xls (2026-12-08). Set
#    REFRESH_GPR=1 to download the latest official file over it instead.
if [ "${REFRESH_GPR:-0}" = "1" ]; then
  curl -fsSL -o ../external/data_gpr_export.xls \
    https://www.matteoiacoviello.com/gpr_files/data_gpr_export.xls
fi

# 3) Federal Reserve H.10 exchange rates (monthly), via datahub.io/core
clone_pinned https://github.com/datasets/exchange-rates.git fx "${FX_COMMIT:-187f9428eab77b2bd169663fe877a77205a65130}"

echo "Raw data ready in $(pwd)"
