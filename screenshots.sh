#!/usr/bin/env bash
# screenshots.sh -- shows each result on its own screen so it can be screenshotted.
#
#   bash run_all.sh            # first: builds data/, mlflow.db and the result files
#   bash screenshots.sh        # then: 18 screens; take the screenshot, press Enter for the next one
#   bash screenshots.sh 12     # start again from screen 12
#
# Maximise the terminal first. Screen 10 is taken in a browser.
# Everything shown is run live, except screen 7 (the A3 tables written by run_all.sh).
set -uo pipefail
cd "$(dirname "$0")"

if [[ -z "${VIRTUAL_ENV:-}" && -f .venv/bin/activate ]]; then
    source .venv/bin/activate
fi
export MLFLOW_TRACKING_URI="${MLFLOW_TRACKING_URI:-sqlite:///mlflow.db}"
export MLFLOW_DISABLE_AGENT_HINT=1 PYTHONWARNINGS=ignore

for f in data/eta_v1.joblib data/eta_v2.joblib data/eta_sample.csv mlflow.db runlogs/a3_tables.md; do
    [[ -e $f ]] || { echo "missing $f: run 'bash run_all.sh' first" >&2; exit 1; }
done

FROM=${1:-1}
TOTAL=18
API=http://127.0.0.1:8000
PREDICT=$API/v1/models/eta:predict
ROW1='{"distance_km": 21.3, "n_stops": 10, "hour": 8, "weekday": 2, "traffic_index": 0.4, "rain": 1, "weight_kg": 6.2}'
ROW2='{"distance_km": 120, "n_stops": 4, "hour": 14, "weekday": 5, "traffic_index": 0.7, "rain": 0, "weight_kg": 2.0}'
INFEASIBLE='{"distance_km": 200, "n_stops": 25, "hour": 10, "weekday": 1, "traffic_index": 0.5, "rain": 0, "weight_kg": 3.0}'
OUT_OF_RANGE='{"distance_km": 21.3, "n_stops": 10, "hour": 25, "weekday": 2, "traffic_index": 0.4, "rain": 2, "weight_kg": 0}'
JSON="-H 'Content-Type: application/json'"

PIDS=()
CURRENT=""
cleanup() { for pid in "${PIDS[@]:-}"; do [[ -n "$pid" ]] && kill -- "-$pid" 2>/dev/null || true; done; }
trap cleanup EXIT

wait_http() {   # url, seconds, log file: stop the script with the server log if it never answers
    for _ in $(seq "$2"); do curl -sf -o /dev/null "$1" && return 0; sleep 1; done
    echo "timeout waiting for $1; last lines of $3:" >&2; tail -20 "$3" >&2; exit 1
}
need_port() {   # port: wait up to 10 s for it to be free, else stop
    for _ in $(seq 10); do
        (exec 3<>"/dev/tcp/127.0.0.1/$1") 2>/dev/null || return 0
        sleep 1
    done
    echo "port $1 is already in use; find the program with: ss -ltnp | grep :$1" >&2; exit 1
}
start_bg() {    # log file, command...  (own process group so the whole tree can be killed)
    local log=$1; shift
    setsid "$@" >"$log" 2>&1 &
    PIDS+=($!)
}
use_server() {  # rest-v1 | rest-v2 | ui | shadow | none; starts it unless it is already up
    [[ $CURRENT == "$1" ]] && return
    cleanup; PIDS=(); sleep 1
    CURRENT=$1
    echo "starting $1 ..."
    case $1 in
        rest-v1|rest-v2)
            need_port 8000
            start_bg runlogs/shots_$1.log env ETA_MODEL="data/eta_${1#rest-}.joblib" \
                python -m uvicorn --app-dir partA eta_app:app --host 127.0.0.1 --port 8000 --no-access-log
            wait_http $API/healthz 60 runlogs/shots_$1.log ;;
        ui)
            need_port 5000
            start_bg runlogs/shots_ui.log mlflow ui --backend-store-uri "$MLFLOW_TRACKING_URI" \
                --host 127.0.0.1 --port 5000
            wait_http http://127.0.0.1:5000/ 120 runlogs/shots_ui.log ;;
        shadow)
            need_port 5101; need_port 5102
            start_bg runlogs/shots_prod.log mlflow models serve -m models:/eta-model@prod -p 5101 --env-manager local
            start_bg runlogs/shots_cand.log mlflow models serve -m models:/eta-model@candidate -p 5102 --env-manager local
            wait_http http://127.0.0.1:5101/ping 120 runlogs/shots_prod.log
            wait_http http://127.0.0.1:5102/ping 120 runlogs/shots_cand.log ;;
    esac
}

banner() {      # title
    clear 2>/dev/null || printf '\n\n'
    printf '\033[1;36m==== Screenshot %s/%s: %s ====\033[0m\n\n' "$n" "$TOTAL" "$1"
}
run() {         # command line, shown and then run
    printf '\033[1m$ %s\033[0m\n' "$1"
    eval "$1"
    echo
}
pause() { read -rp $'\n>>> Take the screenshot, then press Enter ' _; }

s1() {
    banner "machine (report: machine description)"
    run "grep PRETTY_NAME /etc/os-release"
    run "lscpu | grep -E '^(Model name|CPU\(s\)|Thread\(s\) per core|Core\(s\) per socket)'"
    run "grep MemTotal /proc/meminfo"
    run "python --version"
    run "git log --oneline -1"
}
s2() {
    banner "A2 tests"
    run "python -m pytest partA -v -p no:cacheprovider"
}
s3() {
    use_server rest-v1
    banner "A1 valid request: predictions, model_version, request id echoed"
    run "curl -si $PREDICT $JSON -H 'X-Request-ID: demo-123' -d '{\"instances\": [$ROW1, $ROW2]}'"
    run "curl -si $API/healthz"
}
s4() {
    use_server rest-v1
    banner "A1 errors: infeasible, out of range, empty batch (all 422)"
    run "curl -si $PREDICT $JSON -d '{\"instances\": [$INFEASIBLE]}'"
    run "curl -s -w '\n-> HTTP %{http_code}\n' $PREDICT $JSON -d '{\"instances\": [$OUT_OF_RANGE]}'"
    run "curl -s -w '\n-> HTTP %{http_code}\n' $PREDICT $JSON -d '{\"instances\": []}'"
}
s5() {
    use_server rest-v1
    banner "A1 /metrics (counter and histogram)"
    run "curl -s $API/metrics"
}
s6() {
    use_server rest-v1
    banner "A3 load test, v1, concurrency 1-16, 4 s each (about 20 s)"
    run "python load_test.py --url $PREDICT --data data/eta_sample.csv --concurrency 1 2 4 8 16 --duration 4"
}
s7() {
    use_server none
    banner "A3 tables from run_all.sh (pinned CPUs, median of repeats)"
    run "cat runlogs/a3_tables.md"
}
s8() {
    banner "B2 tests"
    run "python -m pytest partB -v -p no:cacheprovider"
}
s9() {
    banner "B1 registry table"
    run "python partB/eta_mlflow.py table 2>/dev/null"
}
s10() {
    use_server ui
    banner "B1 in the MLflow UI (browser)"
    echo "Open http://127.0.0.1:5000/#/models/eta-model in a browser."
    echo "Screenshot the page: Version 1 with alias @prod, Version 2 with alias @candidate."
    echo "Optional second screenshot: click Version 2 and capture its Schema section."
}
s11() {
    use_server none
    banner "B1 signature, input example and pinned requirements"
    run "python - 2>/dev/null <<'EOF'
import mlflow, pathlib
for alias in ('prod', 'candidate'):
    uri = f'models:/eta-model@{alias}'
    info = mlflow.models.get_model_info(uri)
    print(uri, '->', info.model_uri)
    print('  signature inputs: ', info.signature.inputs)
    print('  signature outputs:', info.signature.outputs)
    path = pathlib.Path(mlflow.artifacts.download_artifacts(uri))
    print('  input_example.json:', (path / 'input_example.json').read_text()[:110], '...')
print('requirements.txt (candidate):')
print((path / 'requirements.txt').read_text())
EOF"
}
s12() {
    use_server none
    banner "B2 gate, default thresholds"
    run "python partB/eta_mlflow.py gate 2>/dev/null"
}
s13() {
    banner "B2 gate, --min-rel-gain 0.60"
    run "python partB/eta_mlflow.py gate --min-rel-gain 0.60 2>/dev/null"
}
s14() {
    use_server shadow
    banner "B3 shadow (prod :5101, candidate :5102) and alias check"
    run "python partB/eta_mlflow.py shadow 2>/dev/null"
    run "python partB/eta_mlflow.py alias-check 2>/dev/null"
}
s15() {
    use_server none
    banner "C2 Ray verification (about 3 minutes, shown when done)"
    need_port 8000
    echo "running python partC/verify_ray.py --autoscale-demo ..."
    if ! python -u partC/verify_ray.py --autoscale-demo >runlogs/shots_ray.txt 2>runlogs/shots_ray_err.txt; then
        tail -20 runlogs/shots_ray.txt runlogs/shots_ray_err.txt
        echo "verify_ray.py failed; full output in runlogs/shots_ray.txt and runlogs/shots_ray_err.txt" >&2
        exit 1
    fi
    banner "C2 Ray verification: the five checks"
    printf '\033[1m$ python partC/verify_ray.py --autoscale-demo    (part 1 of 2)\033[0m\n'
    sed '/^\[autoscale demo\]/,$d' runlogs/shots_ray.txt
}
s16() {
    [[ -s runlogs/shots_ray.txt ]] || { echo "runlogs/shots_ray.txt missing: run 'bash screenshots.sh 15'"; return; }
    banner "C1 autoscaling: candidate 1 -> 3 replicas under load"
    printf '\033[1m$ python partC/verify_ray.py --autoscale-demo    (part 2 of 2)\033[0m\n'
    sed -n '/^\[autoscale demo\]/,/after load:/p' runlogs/shots_ray.txt
}
s17() {
    use_server rest-v2
    banner "D1 smoke test on v2: GO"
    run "python partD/smoke_eta.py --url $API --expect-version v2; echo \"exit code: \$?\""
}
s18() {
    use_server rest-v1
    banner "D1 smoke test on v1: NO-GO"
    run "python partD/smoke_eta.py --url $API --expect-version v1; echo \"exit code: \$?\""
}

for n in $(seq "$FROM" "$TOTAL"); do
    "s$n"
    pause
done
clear 2>/dev/null || true
echo "Done: $((TOTAL - FROM + 1)) screens."
