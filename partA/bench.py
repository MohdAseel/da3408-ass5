"""bench.py -- repeatable load test for eta_app (Part A3).

Starts uvicorn, pins the server and the load generator to separate physical
cores (unpinned runs on a hybrid P/E-core laptop jumped between ~320 and ~510
rps), runs load_test.py several times and keeps every raw run plus the
per-concurrency median.

  python partA/bench.py --workers 1 --out runlogs/bench_w1.json
  python partA/bench.py --workers 2 --out runlogs/bench_w2.json
  python partA/bench.py --workers 1 --concurrency 1 --batch 100 --out runlogs/batch100.json
  python partA/bench.py --workers 2 --clients 2 --concurrency 8 --out runlogs/two_clients_w2.json

CPU sets are picked automatically on Linux (one hyperthread per physical core,
P-cores first if the kernel exposes them); --server-cpus / --client-cpus override,
--no-pin disables pinning.
"""
import argparse, json, os, statistics, subprocess, sys, tempfile, time
from pathlib import Path

import psutil, requests

ROOT = Path(__file__).resolve().parent.parent
SYS_CPU = Path("/sys/devices/system/cpu")


def parse_cpu_list(text):
    """'0-3,8,10-11' -> [0, 1, 2, 3, 8, 10, 11]"""
    cpus = []
    for part in text.strip().split(","):
        if part:
            lo, _, hi = part.partition("-")
            cpus.extend(range(int(lo), int(hi or lo) + 1))
    return cpus


def physical_cores():
    """One logical CPU per physical core, fast cores first. Empty list if unknown."""
    if not SYS_CPU.exists() or not hasattr(os, "sched_getaffinity"):
        return []
    fast = Path("/sys/devices/cpu_core/cpus")          # P-cores on Intel hybrid CPUs
    fast = set(parse_cpu_list(fast.read_text())) if fast.exists() else set()
    seen, firsts = set(), []
    for cpu in sorted(os.sched_getaffinity(0)):
        siblings = SYS_CPU / f"cpu{cpu}" / "topology" / "thread_siblings_list"
        key = siblings.read_text().strip() if siblings.exists() else str(cpu)
        if key not in seen:
            seen.add(key)
            firsts.append(cpu)
    return sorted(firsts, key=lambda c: (c not in fast, c))


def choose_cpus(args):
    if args.no_pin or not hasattr(os, "sched_setaffinity"):
        return None, None
    if args.server_cpus and args.client_cpus:
        return args.server_cpus, args.client_cpus
    cores = physical_cores()
    if len(cores) < 6:
        print(f"note: only {len(cores)} physical cores detected, not pinning", file=sys.stderr)
        return None, None
    return args.server_cpus or cores[:2], args.client_cpus or cores[2:6]


def pinned(cpus):
    """Popen preexec_fn that pins the child before it starts. Pinning a running process
    afterwards only moves its main thread; threads it already has stay unpinned."""
    if not cpus:
        return None
    return lambda: os.sched_setaffinity(0, cpus)


def start_server(workers, port, cpus, model):
    env = {**os.environ, "ETA_MODEL": model}
    cmd = [sys.executable, "-m", "uvicorn", "--app-dir", "partA", "eta_app:app",
           "--host", "127.0.0.1", "--port", str(port), "--workers", str(workers), "--no-access-log"]
    srv = subprocess.Popen(cmd, cwd=ROOT, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                           preexec_fn=pinned(cpus))
    deadline = time.time() + 60
    while time.time() < deadline:
        try:
            if requests.get(f"http://127.0.0.1:{port}/healthz", timeout=1).ok:
                break
        except requests.RequestException:
            time.sleep(0.3)
    else:
        stop_server(srv)
        raise RuntimeError("server did not start")
    time.sleep(2 if workers > 1 else 0.5)          # let every worker finish importing
    return srv


def stop_server(srv):
    try:
        procs = psutil.Process(srv.pid).children(recursive=True) + [psutil.Process(srv.pid)]
    except psutil.Error:
        return
    for p in procs:
        try:
            p.kill()
        except psutil.Error:
            pass
    srv.wait()


def load_test(url, conc, duration, batch, cpus, clients=1):
    """Run `clients` load_test.py processes at once; returns one merged result list."""
    shares = [cpus[i::clients] for i in range(clients)] if cpus else [None] * clients
    with tempfile.TemporaryDirectory() as tmp:
        procs, outs = [], []
        for i in range(clients):
            out = os.path.join(tmp, f"r{i}.json")
            cmd = [sys.executable, "load_test.py", "--url", url, "--data", "data/eta_sample.csv",
                   "--concurrency", *map(str, conc), "--duration", str(duration),
                   "--batch", str(batch), "--out", out]
            procs.append(subprocess.Popen(cmd, cwd=ROOT, stdout=subprocess.DEVNULL,
                                          preexec_fn=pinned(shares[i])))
            outs.append(out)
        if any(p.wait() != 0 for p in procs):
            raise RuntimeError("load_test.py failed")
        results = [json.load(open(o)) for o in outs]
    if clients == 1:
        return results[0]
    merged = []                    # throughput adds up; latency percentiles: worst client
    for rows in zip(*results):
        merged.append({"concurrency": sum(r["concurrency"] for r in rows),
                       "requests": sum(r["requests"] for r in rows),
                       "rps": round(sum(r["rps"] for r in rows), 1),
                       **{k: max(r[k] for r in rows) for k in ("p50_ms", "p95_ms", "p99_ms")},
                       "errors": sum(r["errors"] for r in rows),
                       "per_client_rps": [r["rps"] for r in rows]})
    return merged


def summarise(runs):
    rows = []
    for i, first in enumerate(runs[0]):
        same = [r[i] for r in runs]
        row = {k: statistics.median(x[k] for x in same)
               for k in ("rps", "p50_ms", "p95_ms", "p99_ms")}
        rows.append({"concurrency": first["concurrency"], **row,
                     "requests": [x["requests"] for x in same],
                     "errors": sum(x["errors"] for x in same),
                     "rps_range": [min(x["rps"] for x in same), max(x["rps"] for x in same)],
                     "p95_range": [min(x["p95_ms"] for x in same), max(x["p95_ms"] for x in same)]})
    return rows


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--concurrency", type=int, nargs="+", default=[1, 2, 4, 8, 16])
    ap.add_argument("--duration", type=float, default=4)
    ap.add_argument("--batch", type=int, default=1)
    ap.add_argument("--repeats", type=int, default=5)
    ap.add_argument("--clients", type=int, default=1, help="parallel load_test.py processes")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--model", default="data/eta_v1.joblib")
    ap.add_argument("--server-cpus", type=int, nargs="+")
    ap.add_argument("--client-cpus", type=int, nargs="+")
    ap.add_argument("--no-pin", action="store_true")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    server_cpus, client_cpus = choose_cpus(a)
    srv = start_server(a.workers, a.port, server_cpus, a.model)
    try:
        url = f"http://127.0.0.1:{a.port}/v1/models/eta:predict"
        load_test(url, [4], 2, a.batch, client_cpus)                   # warm-up, discarded
        runs = [load_test(url, a.concurrency, a.duration, a.batch, client_cpus, a.clients)
                for _ in range(a.repeats)]
    finally:
        stop_server(srv)

    summary = summarise(runs)
    config = {"workers": a.workers, "batch": a.batch, "duration": a.duration, "repeats": a.repeats,
              "clients": a.clients, "server_cpus": server_cpus, "client_cpus": client_cpus,
              "model": a.model}
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    json.dump({"config": config, "median": summary, "runs": runs}, open(a.out, "w"), indent=2)
    print(json.dumps(config))
    print(f"{'conc':>4} {'rps':>7} {'p50':>6} {'p95':>6} {'p99':>6}  rps range       p95 range")
    for r in summary:
        print(f"{r['concurrency']:>4} {r['rps']:>7} {r['p50_ms']:>6} {r['p95_ms']:>6} {r['p99_ms']:>6}"
              f"  {str(r['rps_range']):15s} {r['p95_range']}")
