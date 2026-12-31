# ISAC_Indoor_Thermal_Tracking

Experimental codebase, public thermopile datasets, result tables, unit tests, and figure-generation scripts accompanying:

> **Observability-Gated Filtering and Task-Oriented Spatial Reporting for Indoor Thermal Tracking**  
> Panagiotis Tirchas and George T. Karetsos (University of Thessaly)

This repository contains **only** the experimental code, data, unit tests, and pure matplotlib figure scripts (no LaTeX or PDF manuscript sources).

## Repository Layout

- `data/` — Bundled public 8×8 Panasonic AMG8833 thermopile CSVs (~25 MB total; see [`data/README.md`](data/README.md) for citations and licenses):
  - `data/open-thermopile-dataset/` — Faulkner *et al.* (2022) Day-1 (`subject1`, `subject1_coat`) and Day-2 (`subject1`–`subject4`) 10 Hz ceiling tracks (`57,067` frames).
  - `data/thermal-occupancy-monitor/` — Papanashi *et al.* (2025) vacant Study Pod (`0 persons`, `2,413` post-warmup frames at ~3.9 Hz).
- `scripts/` — Reproducible entry points:
  - `download_data.sh` — Optional script to fetch fresh upstream copies of the public datasets.
  - `run_all_experiments.sh` — End-to-end training, prediction, matched-control, audit, and figure pipeline.
  - `generate_figures.py` — Pure matplotlib generator for all 7 result/geometry figures (zero LaTeX).
  - `voi_osr_visuals.py`, `geometry_figures.py` — Vector schematic helpers.
- `revision/research/` — `HOC-Net` (`voi_hoc.py`), `Workspace-OU OG-KF` & `VoI-OSR` scheduler (`voi_tracker.py`), uncoded/soft-Viterbi FEC & conventional VoI/KL comparators (`voi_baselines.py`), training (`voi_fit.py`), evaluation (`voi_study.py`), audits (`voi_audit.py`, `voi_prop3_primary.py`), 2×3 gating factorial (`voi_ogkf_factorial.py`), budget-matched 4-fold LOSO (`voi_gates_and_loso.py`), 5-seed replication (`voi_multiseed.py`), no-KF `Raw-HOC+ZOH` & `SCTracker-Mult` controls (`voi_nokf_and_sctracker.py`), matched remote+local gates & pilot-loss audit (`voi_matched_remote_gates.py`), and prerequisite baselines (`thermal_measured_cnn.py`, `faulkner_benchmark.py`, `faulkner_hybrid.py`).
- `revision/jispin/`, `revision/configs/`, `experiment/` — Shared OFDM PHY, ARQ, config, and helper modules.
- `revision/tests/` — Unit tests covering causality, wire serialization, CRC-16, soft-Viterbi FEC, Propositions 1–3, Gaussian KL, and PHY modeling.
- `revision/runs/` — Precomputed CSV/JSON result tables (`faulkner-benchmark-v1`, `voi-osr-v5`–`v11`) and `primary_trajectories.npz` (so all 7 figures regenerate immediately without retraining).

## Quickstart

### 1. Environment Setup (Python 3.10+)

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements-lock.txt
.venv/bin/pip install -r requirements-torch.txt --index-url https://download.pytorch.org/whl/cpu
```

### 2. Run Unit Tests

```bash
make -C revision test
```

### 3. Regenerate All 7 Figures (~2 seconds, No Retraining Needed)

```bash
export PYTHONPATH=revision:experiment/src
export ISAC_CONFIG_ROOT="$PWD/experiment/configs"
.venv/bin/python scripts/generate_figures.py --out figures
```

### 4. Re-Run Full Training, Prediction, and Evaluation From Scratch

```bash
bash scripts/run_all_experiments.sh runs-repro
```

This writes fresh checkpoints, trajectories, CSV/JSON tables, and regenerated figures into `runs-repro/` without overwriting the reference tables in `revision/runs/`.

## Citation & Datasets

If you use this codebase, please cite the accompanying manuscript and the two underlying public datasets:

- **Open Thermopile Dataset:** N. Faulkner *et al.*, "Machine learning techniques for device-free localization using low-resolution thermopiles," *IEEE Internet Things J.*, vol. 9, no. 19, pp. 18681–18694, 2022. DOI: `10.1109/JIOT.2022.3161646` (GitHub commit `d29ab9ad1eb50ca291fd6fb3345add1cd421f160`).
- **Grid-EYE Study Pod Dataset:** S. Papanashi *et al.*, "Grid-EYE dataset for human occupancy detection and counting in a study pod," *IEEE DataPort*, 2025. DOI: `10.21227/0pwe-g126`.

## License

Code authored in this repository is released under the MIT License (`LICENSE`). Bundled third-party datasets under `data/` remain subject to their respective upstream terms and attribution requirements.
