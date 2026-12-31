# Bundled Public Datasets

Both public 8×8 Panasonic AMG8833 thermopile datasets used by the experiments are included here (with nested `.git/` folders and unrelated image directories omitted to keep this repository compact):

1. **`open-thermopile-dataset/`** (~24 MB) — **57,067** ceiling-mounted 10 Hz frames with HTC Vive `(x, y)` ground truth:
   - Source: https://github.com/natfaulk/open-thermopile-dataset (commit `d29ab9ad1eb50ca291fd6fb3345add1cd421f160`)
   - Citation: N. Faulkner *et al.*, *IEEE Internet Things J.*, vol. 9, no. 19, pp. 18681–18694, 2022. DOI: `10.1109/JIOT.2022.3161646`
   - Splits:
     - `data/day1/subject1.csv` — 30,239 frames (chronological 80/10/10 train/val/test: 24,191 / 3,024 / 3,024)
     - `data/day1/subject1_coat.csv` — 7,708 same-day, same-participant winter-coat frames
     - `data/day2/subject{1..4}.csv` — 19,120 frames (primary unseen `S2–S4`: 14,116; 4-fold LOSO: all 4 subjects)

2. **`thermal-occupancy-monitor/`** (~1.1 MB) — **2,413** post-warmup vacant-room frames (~3.9 Hz, 630.8 s) from a separate partition-mounted sensor:
   - Source: IEEE DataPort, DOI `10.21227/0pwe-g126`
   - Citation: S. Papanashi *et al.*, "Grid-EYE dataset for human occupancy detection and counting in a study pod," *IEEE DataPort*, 2025.
   - Bundled file: `dataset/0 persons/csv_data/esp32_raw_data.csv` (the only file used by `--vacant-pod`).

To fetch fresh upstream copies, see `scripts/download_data.sh`. Third-party datasets retain their original upstream licenses and citation terms.
