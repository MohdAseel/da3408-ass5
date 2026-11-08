#!/usr/bin/env bash
# run_all.sh -- regenerate every result file of the submission on Linux.
#
#   bash run_all.sh         # about 15 minutes; needs ports 8000, 5101, 5102 free
#
# Recreates data/, mlflow.db, mlruns/ and runlogs/ from scratch, then writes
#   partA/loadtest_results.json, partB/gate_output.txt, partB/shadow_output.txt,
#   partC/verify_output.txt, partD/smoke_output.txt
# and prints the A3 tables for the report (also saved in runlogs/a3_tables.md).
set -euo pipefail
cd "$(dirname "$0")"

if [[ -z "${VIRTUAL_ENV:-}" && -f .venv/bin/activate ]]; then
    source .venv/bin/activate          # mlflow models serve needs the venv's uvicorn on PATH
fi
export MLFLOW_TRACKING_URI="${MLFLOW_TRACKING_URI:-sqlite:///mlflow.db}"
export MLFLOW_DISABLE_AGENT_HINT=1 PYTHONWARNINGS=ignore

PIDS=()
cleanup() { for pid in "${PIDS[@]:-}"; do [[ -n "$pid" ]] && kill -- "-$pid" 2>/dev/null || true; done; }
trap cleanup EXIT

wait_http() {   # url, seconds
    for _ in $(seq "$2"); do curl -sf -o /dev/null "$1" && return 0; sleep 1; done
    echo "timeout waiting for $1" >&2; return 1
}
start_bg() {    # log file, command...  (own process group so the whole tree can be killed)
    local log=$1; shift
    setsid "$@" >"$log" 2>&1 &
    PIDS+=($!)
}
stop_bg() { cleanup; PIDS=(); sleep 1; }
step() { echo; echo "=== $* ($(date +%T))"; }

step "data"
rm -rf data runlogs mlflow.db mlruns
mkdir -p runlogs
python eta_data.py
python -c "import pandas as pd, eta_data; pd.read_csv('data/eta_fresh.csv')[eta_data.FEATURES].head(200).to_csv('data/eta_sample.csv', index=False)"
python -c "import platform, os, psutil; print(platform.python_version(), len(os.sched_getaffinity(0)), 'usable CPUs', round(psutil.virtual_memory().total / 2**30, 1), 'GB RAM')"

step "tests"
python -m pytest partA partB -q -p no:cacheprovider

REPEATS="${REPEATS:-5}"
step "A3 load tests ($REPEATS repeats each, CPU-pinned)"
python partA/bench.py --workers 1 --repeats $REPEATS --out runlogs/bench_w1.json
python partA/bench.py --workers 1 --concurrency 24 32 --repeats $REPEATS --out runlogs/bench_w1_high.json
python partA/bench.py --workers 1 --concurrency 1 --batch 1 --repeats $REPEATS --out runlogs/batch1.json
python partA/bench.py --workers 1 --concurrency 1 --batch 100 --repeats $REPEATS --out runlogs/batch100.json
python partA/bench.py --workers 2 --repeats $REPEATS --out runlogs/bench_w2.json
python partA/bench.py --workers 1 --clients 2 --concurrency 8 --repeats $REPEATS --out runlogs/two_clients_w1.json
python partA/bench.py --workers 2 --clients 2 --concurrency 8 --repeats $REPEATS --out runlogs/two_clients_w2.json
python partA/collect_results.py | tee runlogs/a3_tables.md

step "B1 register"
python partB/eta_mlflow.py register 2>runlogs/register_err.txt

step "B2 gate"
{
    echo "### python partB/eta_mlflow.py gate   (default thresholds)"
    python partB/eta_mlflow.py gate 2>/dev/null
    echo
    echo "### python partB/eta_mlflow.py gate --min-rel-gain 0.60"
    python partB/eta_mlflow.py gate --min-rel-gain 0.60 2>/dev/null
} > partB/gate_output.txt
grep -E "^###|promote" partB/gate_output.txt

step "B3 shadow"
start_bg runlogs/serve_prod.log mlflow models serve -m models:/eta-model@prod -p 5101 --env-manager local
start_bg runlogs/serve_cand.log mlflow models serve -m models:/eta-model@candidate -p 5102 --env-manager local
wait_http http://127.0.0.1:5101/ping 120
wait_http http://127.0.0.1:5102/ping 120
{
    echo "### python partB/eta_mlflow.py shadow"
    echo "# prod (models:/eta-model@prod) on :5101, candidate (models:/eta-model@candidate) on :5102, both 'mlflow models serve --env-manager local'"
    echo "# 200 rows of data/eta_fresh.csv, one row per request, same rows to both servers"
    python partB/eta_mlflow.py shadow 2>/dev/null
    echo
    echo "### python partB/eta_mlflow.py alias-check   (prod moved while the :5101 server keeps running)"
    python partB/eta_mlflow.py alias-check 2>/dev/null
} > partB/shadow_output.txt
cat partB/shadow_output.txt
stop_bg

step "C2 Ray verification"
python partC/verify_ray.py --autoscale-demo > partC/verify_output.txt 2>runlogs/verify_err.txt
grep -E "PASS|FAIL|share|replicas=" partC/verify_output.txt

step "D1 smoke tests"
: > partD/smoke_output.txt
smoke() {   # model, smoke args...
    local model=$1; shift
    start_bg runlogs/uv_smoke.log env ETA_MODEL="data/eta_$model.joblib" \
        python -m uvicorn --app-dir partA eta_app:app --host 127.0.0.1 --port 8000 --no-access-log
    wait_http http://127.0.0.1:8000/healthz 60
    {
        echo "### server: ETA_MODEL=data/eta_$model.joblib ; python partD/smoke_eta.py $*"
        python partD/smoke_eta.py "$@" && rc=0 || rc=$?
        echo "exit code: $rc"; echo
    } >> partD/smoke_output.txt
    stop_bg
}
smoke v1 --url http://127.0.0.1:8000 --expect-version v1
smoke v2 --url http://127.0.0.1:8000 --expect-version v2
smoke v1 --url http://127.0.0.1:8000 --expect-version v2
smoke v1 --url http://127.0.0.1:8000 --expect-version v1 --max-p95-ms 1
cat partD/smoke_output.txt

step "done"
