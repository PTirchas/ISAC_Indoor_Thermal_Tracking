#!/usr/bin/env bash
# Optional helper to download fresh upstream copies of the two public datasets.
set -euo pipefail

DEST="${1:-data-fresh}"
mkdir -p "$DEST"

if [ ! -d "$DEST/open-thermopile-dataset" ]; then
  git clone https://github.com/natfaulk/open-thermopile-dataset.git "$DEST/open-thermopile-dataset"
  git -C "$DEST/open-thermopile-dataset" checkout d29ab9ad1eb50ca291fd6fb3345add1cd421f160
else
  echo "Already exists: $DEST/open-thermopile-dataset"
fi

cat <<'EOF'

Grid-EYE Study Pod dataset (vacant-room 0 persons CSV):
  IEEE DataPort DOI: https://doi.org/10.21227/0pwe-g126
  (Requires an IEEE DataPort account to download directly.)
  Place the extracted file at:
    data/thermal-occupancy-monitor/dataset/0 persons/csv_data/esp32_raw_data.csv
EOF
