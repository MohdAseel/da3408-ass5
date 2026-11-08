# Module 4 assignment: SwiftParcel ETA service

Tested on Ubuntu 26.04 LTS with its system Python 3.14. Every command runs from this folder (the submission root).

## Setup

    sudo apt install git python3-venv python3-pip curl    # Ubuntu's python3 has no venv module without this
    git clone https://github.com/MohdAseel/da3408-ass5.git
    cd da3408-ass5
    python3 -m venv .venv
    source .venv/bin/activate
    pip install -r requirements.txt
    python eta_data.py
    python -c "import pandas as pd, eta_data; pd.read_csv('data/eta_fresh.csv')[eta_data.FEATURES].head(200).to_csv('data/eta_sample.csv', index=False)"

Keep the venv activated in every terminal: `mlflow models serve` starts `uvicorn` by name, so `.venv/bin` must be on PATH.

## Everything in one go

    bash run_all.sh

This takes about 15 minutes and needs ports 8000, 5101 and 5102 free.

- **What it deletes first:** `data/`, `runlogs/`, `mlflow.db` and `mlruns/`. They are rebuilt, so the registry starts again at versions 1 and 2.
- **What it does:** runs the tests, the load tests, MLflow registration, the gate and shadow comparison, the Ray verification and the smoke tests.
- **What it writes:**
  - `partA/loadtest_results.json`
  - `partB/gate_output.txt`
  - `partB/shadow_output.txt`
  - `partC/verify_output.txt`
  - `partD/smoke_output.txt`
- **Report tables:** the A3 tables for the report are printed and also saved to `runlogs/a3_tables.md`.

The report is `REPORT.pdf`, built from `REPORT.tex` with `latexmk -pdf REPORT.tex` (needs `sudo apt install texlive-latex-recommended texlive-fonts-recommended latexmk`). On a new machine, run `run_all.sh` once and then update REPORT.tex from the new files:

- the machine section at the top;
- the A3 tables from `runlogs/a3_tables.md`;
- the gate and shadow p95 values from the Part B output files;
- the autoscaling timing from `partC/verify_output.txt`.

The committed outputs and report numbers come from the machine described in REPORT.pdf.

## Screenshots

After `run_all.sh`, maximise the terminal and run:

    bash screenshots.sh        # 18 screens; take the screenshot, press Enter for the next
    bash screenshots.sh 12     # start again from screen 12

Each screen starts the server it needs and shows one result. Screen 10 is taken in a browser (MLflow UI on port 5000), and screen 15 runs the Ray verification for about 3 minutes before it shows anything.

The sections below are the same steps run one at a time.

## Part A

    pytest partA
    uvicorn --app-dir partA eta_app:app --host 127.0.0.1 --port 8000      # ETA_MODEL defaults to data/eta_v1.joblib

The load tests start and stop their own server, pin CPUs, and repeat each run 5 times:

    python partA/bench.py --workers 1 --out runlogs/bench_w1.json
    python partA/bench.py --workers 1 --concurrency 24 32 --out runlogs/bench_w1_high.json
    python partA/bench.py --workers 1 --concurrency 1 --batch 1   --out runlogs/batch1.json
    python partA/bench.py --workers 1 --concurrency 1 --batch 100 --out runlogs/batch100.json
    python partA/bench.py --workers 2 --out runlogs/bench_w2.json
    python partA/bench.py --workers 1 --clients 2 --concurrency 8 --out runlogs/two_clients_w1.json
    python partA/bench.py --workers 2 --clients 2 --concurrency 8 --out runlogs/two_clients_w2.json
    python partA/collect_results.py          # writes partA/loadtest_results.json, prints the tables

How `bench.py` chooses CPUs:

- It reads the CPU layout from `/sys`, takes one hyperthread per physical core (P-cores first on Intel hybrid CPUs), and gives 2 cores to the server and 4 to the load generator.
- `--server-cpus` and `--client-cpus` choose the CPUs by hand. `--no-pin` turns pinning off.

## Part B

    export MLFLOW_TRACKING_URI=sqlite:///mlflow.db      # also the default
    pytest partB
    python partB/eta_mlflow.py register
    python partB/eta_mlflow.py gate
    python partB/eta_mlflow.py gate --min-rel-gain 0.60
    mlflow models serve -m models:/eta-model@prod      -p 5101 --env-manager local &
    mlflow models serve -m models:/eta-model@candidate -p 5102 --env-manager local &
    python partB/eta_mlflow.py shadow
    python partB/eta_mlflow.py alias-check

Running `register` again adds versions 3 and 4 and moves the aliases to them. Delete `mlflow.db` and `mlruns/` for a clean registry.

## Part C

    python partC/verify_ray.py                     # the five checks, about 1 minute
    python partC/verify_ray.py --autoscale-demo    # plus 60 s of load to watch the candidate scale

## Part D

    uvicorn --app-dir partA eta_app:app --host 127.0.0.1 --port 8000 &
    python partD/smoke_eta.py --url http://127.0.0.1:8000 --expect-version v1 --max-p95-ms 80
