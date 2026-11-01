"""verify_ray.py -- deploys eta_ray on a 2-CPU Ray and checks the sticky canary.

Run from the submission root:  python partC/verify_ray.py [--autoscale-demo] > partC/verify_output.txt
"""
import argparse
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd
import ray
import requests
from ray import serve

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import eta_ray  # noqa: E402

URL = "http://127.0.0.1:8000/v1/models/eta:predict"
APP = "eta"
N_CUSTOMERS, WEIGHT, NEW_WEIGHT = 1000, 0.2, 0.5
FEATURES = ["distance_km", "n_stops", "hour", "weekday", "traffic_index", "rain", "weight_kg"]
ROW = pd.read_csv(eta_ray.ROOT / "data" / "eta_fresh.csv")[FEATURES].head(1).to_dict(orient="records")[0]
session = requests.Session()


def call(customer_id, beta=False):
    headers = {"X-Beta": "1"} if beta else {}
    r = session.post(URL, json={"customer_id": customer_id, "instances": [ROW]}, headers=headers, timeout=30)
    r.raise_for_status()
    body = r.json()
    assert body["model_version"] == body["arm"], body           # the arm label matches the model that answered
    return body


def arms_for(ids, replicas=None):
    with ThreadPoolExecutor(8) as ex:
        bodies = list(ex.map(call, ids))
    if replicas is not None:
        replicas.update(b["served_by"] for b in bodies)
    return dict(zip(ids, (b["arm"] for b in bodies)))


def deploy(weight, extra_work_ms=0.0):
    serve.run(eta_ray.build(weight=weight, extra_work_ms=extra_work_ms), name=APP, route_prefix="/")
    for _ in range(60):
        try:
            if session.get("http://127.0.0.1:8000/healthz", timeout=2).json()["weight"] == weight:
                return
        except Exception:
            pass
        time.sleep(1)
    raise RuntimeError("app did not become ready")


def show_status(label):
    print(f"\n[{label}] serve status")
    for name, info in serve.status().applications[APP].deployments.items():
        print(f"  {name:20s} {info.status.value:8s} replicas={dict(info.replica_states)}")


def check(cond, msg):
    print(("PASS " if cond else "FAIL ") + msg)
    assert cond, msg


def main():
    ray.init(num_cpus=2, include_dashboard=False, logging_level="ERROR")
    serve.start(http_options={"host": "127.0.0.1", "port": 8000})
    res = ray.cluster_resources()
    print(f"Ray cluster: CPU={res.get('CPU')}")

    deploy(WEIGHT)
    show_status("deployed weight=0.2")
    print(f"candidate autoscaling_config: {eta_ray.AUTOSCALING}")
    print(f"num_cpus per replica: {eta_ray.REPLICA_CPUS}; worst case "
          f"{eta_ray.REPLICA_CPUS * (1 + 2 + eta_ray.AUTOSCALING['max_replicas'])} CPU of {res.get('CPU')}")
    check(eta_ray.REPLICA_CPUS * (1 + 2 + eta_ray.AUTOSCALING["max_replicas"]) <= res.get("CPU"),
          "whole application fits on 2 CPUs at max scale")

    ids = [f"cust-{i:05d}" for i in range(N_CUSTOMERS)]

    # (a) share of customers on the candidate
    replicas_before = set()
    first = arms_for(ids, replicas_before)
    share = sum(a == "v2" for a in first.values()) / N_CUSTOMERS
    print(f"\n(a) {N_CUSTOMERS} customers, weight={WEIGHT}: share on v2 = {share:.3f}")
    check(abs(share - WEIGHT) <= 0.04, "(a) candidate share within +/-4 pp of 0.2")

    # (b) the same 200 customers get the same arm on a second call
    sample = ids[:200]
    second = arms_for(sample)
    changed = [c for c in sample if second[c] != first[c]]
    print(f"\n(b) second call for 200 customers: {len(changed)} changed arm "
          f"(v2 among them: {sum(first[c] == 'v2' for c in sample)})")
    check(not changed, "(b) 200 customers keep their arm on a second call")

    # (c) same after redeploying the identical app (delete + run, so every replica is a new process)
    serve.delete(APP)
    deploy(WEIGHT)
    show_status("redeployed identical app")
    replicas_after = set()
    third = arms_for(sample, replicas_after)
    changed = [c for c in sample if third[c] != first[c]]
    print(f"(c) model replicas before: {sorted(replicas_before)}; after: {sorted(replicas_after)}")
    print(f"(c) after redeploy: {len(changed)} of 200 changed arm")
    check(not replicas_before & replicas_after, "(c) redeploy really started new replica processes")
    check(not changed, "(c) 200 customers keep their arm after redeploying")

    # (d) raise the weight: nobody who was on v2 goes back to v1
    deploy(NEW_WEIGHT)
    show_status("weight raised to 0.5")
    after = arms_for(ids)
    back = [c for c in ids if first[c] == "v2" and after[c] == "v1"]
    moved_up = sum(first[c] == "v1" and after[c] == "v2" for c in ids)
    new_share = sum(a == "v2" for a in after.values()) / N_CUSTOMERS
    print(f"\n(d) weight 0.2 -> 0.5: share on v2 = {new_share:.3f}, moved v1->v2 = {moved_up}, "
          f"moved v2->v1 = {len(back)}")
    check(not back, "(d) no candidate customer moves back to prod after raising the weight")

    # (e) X-Beta: 1 forces the candidate, using 50 customers that are on prod at weight 0.5
    prod_customers = [c for c in ids if after[c] == "v1"][:50]
    forced = [call(c, beta=True) for c in prod_customers]
    plain = [call(c)["arm"] for c in prod_customers[:5]]
    print(f"\n(e) 50 prod customers with X-Beta: 1 -> arms {sorted(set(b['arm'] for b in forced))}, "
          f"versions {sorted(set(b['model_version'] for b in forced))}; same customers without header -> {sorted(set(plain))}")
    check(len(forced) == 50 and all(b["arm"] == "v2" for b in forced), "(e) header override routes 50/50 to v2")
    check(all(a == "v1" for a in plain), "(e) override is per request; without the header they stay on v1")

    print("\nALL CHECKS PASSED")

    # side note for C3: the built-in hash() of the same id differs between two Python processes
    code = "print(hash('cust-00001') % 100)"
    outs = [int(subprocess.run([sys.executable, "-c", code], capture_output=True, text=True).stdout)
            for _ in range(6)]
    print(f"\nnote: hash('cust-00001') % 100 in six fresh interpreters -> {outs} "
          f"(on v2 at weight 0.2 if < 20: {[o < 20 for o in outs]}); "
          f"sha256 bucket('cust-00001') = {eta_ray.bucket('cust-00001'):.4f} in every process")

    if args.autoscale_demo:
        autoscale_demo()
    serve.shutdown()
    ray.shutdown()


def autoscale_demo(seconds=60, concurrency=16):
    """Not one of the five required checks: shows the candidate scaling 1 -> 3 under load."""
    deploy(1.0, extra_work_ms=50)          # everyone on v2, each call ~50 ms
    print(f"\n[autoscale demo] weight=1.0, extra_work_ms=50, {concurrency} concurrent clients for {seconds}s")
    stop = time.time() + seconds

    def worker(i):
        s = requests.Session()
        while time.time() < stop:
            s.post(URL, json={"customer_id": f"load-{i}", "instances": [ROW]}, timeout=30)

    with ThreadPoolExecutor(concurrency) as ex:
        futures = [ex.submit(worker, i) for i in range(concurrency)]
        t0 = time.time()
        while time.time() < stop:
            info = serve.status().applications[APP].deployments["EtaModel_candidate"]
            print(f"  t={time.time() - t0:5.1f}s candidate replicas={dict(info.replica_states)}")
            time.sleep(5)
        for f in futures:
            f.result()
    info = serve.status().applications[APP].deployments["EtaModel_candidate"]
    print(f"  after load: candidate replicas={dict(info.replica_states)} "
          f"(scale-down waits downscale_delay_s={eta_ray.AUTOSCALING['downscale_delay_s']})")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--autoscale-demo", action="store_true", help="also load the candidate and watch it scale")
    args = ap.parse_args()
    main()
