"""collect_results.py -- merge the bench.py runs into partA/loadtest_results.json
and print the A3 tables (markdown) used in the report.

  python partA/collect_results.py            # reads runlogs/*.json written by run_all.sh
"""
import json, os, platform, sys
from pathlib import Path

import psutil

ROOT = Path(__file__).resolve().parent.parent
LOGS = ROOT / "runlogs"
FILES = {"baseline_v1_1_worker": "bench_w1.json",
         "baseline_v1_1_worker_high_concurrency": "bench_w1_high.json",
         "batch1_c1": "batch1.json",
         "batch100_c1": "batch100.json",
         "change_2_workers": "bench_w2.json",
         "client_check_two_clients_1_worker": "two_clients_w1.json",
         "client_check_two_clients_2_workers": "two_clients_w2.json"}


def machine():
    cpu = platform.processor() or platform.machine()
    cpuinfo = Path("/proc/cpuinfo")
    if cpuinfo.exists():
        for line in cpuinfo.read_text().splitlines():
            if line.startswith("model name"):
                cpu = line.split(":", 1)[1].strip()
                break
    os_name = platform.platform()
    release = Path("/etc/os-release")
    if release.exists():
        info = dict(l.split("=", 1) for l in release.read_text().splitlines() if "=" in l)
        os_name = f"{info.get('PRETTY_NAME', '').strip(chr(34))}, kernel {platform.release()}"
    return {"cpu": cpu, "physical_cores": psutil.cpu_count(logical=False),
            "logical_cpus": psutil.cpu_count(),
            "usable_cpus": len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else psutil.cpu_count(),
            "ram_gb": round(psutil.virtual_memory().total / 2**30, 1),
            "os": os_name, "python": platform.python_version()}


def rng(pair):
    return f"{pair[0]:g}-{pair[1]:g}"


def main():
    data = {k: json.load(open(LOGS / f)) for k, f in FILES.items() if (LOGS / f).exists()}
    missing = [f for f in FILES.values() if not (LOGS / f).exists()]
    out = {"machine": machine(), **data}
    json.dump(out, open(ROOT / "partA" / "loadtest_results.json", "w"), indent=2)
    print(f"machine: {json.dumps(out['machine'])}")
    if missing:
        print(f"missing runs (skipped): {missing}", file=sys.stderr)

    base = data["baseline_v1_1_worker"]
    print(f"\npinning: server {base['config']['server_cpus']}, client {base['config']['client_cpus']}\n")
    n = base["config"]["repeats"]
    print(f"| concurrency | rps (median) | rps range ({n} runs) | p50 ms | p95 ms | p99 ms | errors | Little W=N/X ms |")
    print("|---:|---:|---|---:|---:|---:|---:|---:|")
    rows = base["median"] + data.get("baseline_v1_1_worker_high_concurrency", {}).get("median", [])
    for r in rows:
        print(f"| {r['concurrency']} | {r['rps']:.1f} | {rng(r['rps_range'])} | {r['p50_ms']:.1f} | "
              f"{r['p95_ms']:.1f} | {r['p99_ms']:.1f} | {r['errors']} | {1000 * r['concurrency'] / r['rps']:.1f} |")
    xmax = max(r["rps"] for r in rows)
    w0 = rows[0]["p50_ms"]
    print(f"\nX_max = {xmax:.0f} rps -> service time ~ {1000 / xmax:.2f} ms; W0 (c=1 p50) = {w0} ms; "
          f"knee N* = X_max * W0 = {xmax * w0 / 1000:.2f}")
    ok = [r for r in rows if r["p95_ms"] <= 80]
    print(f"highest concurrency with median p95 <= 80 ms: c={ok[-1]['concurrency']} "
          f"({ok[-1]['rps']:.0f} rps, p95 {ok[-1]['p95_ms']} ms)" if ok else "no level meets p95 <= 80 ms")

    if "batch1_c1" in data and "batch100_c1" in data:
        print("\n| batch | rps | ms per request | ms per row |\n|---:|---:|---:|---:|")
        per_req = {}
        for key, b in (("batch1_c1", 1), ("batch100_c1", 100)):
            rps = data[key]["median"][0]["rps"]
            per_req[b] = 1000 / rps
            print(f"| {b} | {rps:.1f} | {per_req[b]:.2f} | {per_req[b] / b:.3f} |")
        print(f"\nper-row ratio {per_req[1] / (per_req[100] / 100):.0f}x; "
              f"marginal cost per extra row {(per_req[100] - per_req[1]) / 99 * 1000:.1f} us")

    if "change_2_workers" in data:
        w2 = {r["concurrency"]: r for r in data["change_2_workers"]["median"]}
        print("\n| concurrency | 1 worker rps | 2 workers rps | 2 workers rps range | 2 workers p95 ms |")
        print("|---:|---:|---:|---|---:|")
        for r in base["median"]:
            x = w2.get(r["concurrency"])
            if x:
                print(f"| {r['concurrency']} | {r['rps']:.1f} | {x['rps']:.1f} | {rng(x['rps_range'])} | {x['p95_ms']:.1f} |")
        peak1 = max(r["rps"] for r in base["median"])
        peak2 = max(r["rps"] for r in data["change_2_workers"]["median"])
        print(f"\npeak 1 worker {peak1:.0f} rps, peak 2 workers {peak2:.0f} rps -> {peak2 / peak1:.2f}x")

    for key in ("client_check_two_clients_1_worker", "client_check_two_clients_2_workers"):
        if key in data:
            runs = [run[0] for run in data[key]["runs"]]
            print(f"{key}: total rps per repeat {[r['rps'] for r in runs]}, "
                  f"per client {[r['per_client_rps'] for r in runs]}")


if __name__ == "__main__":
    main()
