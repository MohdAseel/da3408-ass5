"""smoke_eta.py -- release gate for the Part A ETA service.

  python partD/smoke_eta.py --url http://127.0.0.1:8000 --expect-version v1 [--max-p95-ms 80]

Exit code 0 if every check passes, 1 otherwise.
"""
import argparse
import math
import sys
import time
import uuid

import requests

PREDICT = "/v1/models/eta:predict"
BASE = {"distance_km": 20.0, "n_stops": 8, "hour": 13, "weekday": 2,
        "traffic_index": 0.4, "rain": 0, "weight_kg": 10.0}


def row(**changes):
    return {**BASE, **changes}


class Smoke:
    def __init__(self, url, timeout=5.0):
        self.url = url.rstrip("/")
        self.session = requests.Session()
        self.timeout = timeout
        self.results = []

    def post(self, instances, headers=None):
        return self.session.post(self.url + PREDICT, json={"instances": instances},
                                 headers=headers or {}, timeout=self.timeout)

    def predict(self, instances):
        r = self.post(instances)
        r.raise_for_status()
        return r.json()["predictions"]

    def check(self, name, fn):
        try:
            ok, detail = fn()
        except Exception as exc:              # a crash or timeout is a failed check, not a traceback
            ok, detail = False, f"{type(exc).__name__}: {exc}"
        self.results.append(ok)
        print(f"{'PASS' if ok else 'FAIL'}  {name:34s} {detail}")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", required=True, help="base URL, e.g. http://127.0.0.1:8000")
    ap.add_argument("--expect-version", required=True)
    ap.add_argument("--max-p95-ms", type=float, default=80.0)
    ap.add_argument("--latency-requests", type=int, default=100)
    a = ap.parse_args(argv)
    s = Smoke(a.url)

    def health():
        r = s.session.get(s.url + "/healthz", timeout=s.timeout)
        body = r.json()
        ok = r.status_code == 200 and body.get("status") == "ok" and body.get("model_version") == a.expect_version
        return ok, f"status={r.status_code} body={body}"

    def valid_prediction():
        rid = f"smoke-{uuid.uuid4()}"
        r = s.post([BASE, row(distance_km=60.0)], headers={"X-Request-ID": rid})
        body = r.json()
        preds = body.get("predictions", [])
        ok = (r.status_code == 200 and body.get("model_version") == a.expect_version
              and len(preds) == 2 and all(isinstance(p, (int, float)) and math.isfinite(p) for p in preds)
              and r.headers.get("X-Request-ID") == rid and body.get("request_id") == rid)
        return ok, f"status={r.status_code} version={body.get('model_version')} preds={preds}"

    def plausible_range():
        rows = [row(distance_km=d, n_stops=n, traffic_index=t)
                for d in (1.0, 25.0, 120.0) for n in (1, 12) for t in (0.0, 1.0)]
        preds = s.predict(rows)
        return all(0 < p <= 24 * 60 for p in preds), f"min={min(preds)} max={max(preds)} (want 0 < eta <= 1440)"

    def monotone(field, values):
        def run():
            preds = s.predict([row(**{field: v}) for v in values])
            ok = all(b >= a_ for a_, b in zip(preds, preds[1:]))
            return ok, f"{field} {values} -> {preds}"
        return run

    def rejects(instances, must_contain=None):
        def run():
            r = s.post(instances)
            ok = r.status_code == 422 and (must_contain is None or must_contain in r.text)
            return ok, f"status={r.status_code}"
        return run

    def latency():
        for _ in range(5):
            s.predict([BASE])                  # warm-up
        times = []
        for _ in range(a.latency_requests):
            t0 = time.perf_counter()
            s.predict([BASE])
            times.append((time.perf_counter() - t0) * 1000)
        times.sort()
        p95 = times[min(len(times) - 1, int(0.95 * len(times)))]
        return p95 <= a.max_p95_ms, f"p95={p95:.1f} ms over {len(times)} requests (max {a.max_p95_ms})"

    s.check("healthz + expected version", health)
    s.check("valid batch prediction", valid_prediction)
    s.check("predictions in plausible range", plausible_range)
    s.check("sanity: longer distance not shorter", monotone("distance_km", [2.0, 10.0, 30.0, 60.0, 120.0]))
    s.check("sanity: more traffic not shorter", monotone("traffic_index", [0.0, 0.25, 0.5, 0.75, 1.0]))
    s.check("sanity: more stops not shorter", monotone("n_stops", [1, 5, 10, 20, 40]))
    s.check("invalid input -> 422", rejects([row(distance_km=-5)]))
    s.check("infeasible delivery -> 422", rejects([row(distance_km=200, n_stops=30)], "infeasible"))
    s.check("latency p95 single row", latency)

    passed = sum(s.results)
    print(f"\n{passed}/{len(s.results)} checks passed -> {'GO' if passed == len(s.results) else 'NO-GO'}")
    return 0 if passed == len(s.results) else 1


if __name__ == "__main__":
    sys.exit(main())
