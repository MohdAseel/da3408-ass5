"""eta_mlflow.py -- Part B: registry, promotion gate and shadow comparison.

Run from the submission root (needs data/ from eta_data.py):
  python partB/eta_mlflow.py register
  python partB/eta_mlflow.py gate                     # default thresholds
  python partB/eta_mlflow.py gate --min-rel-gain 0.60
  python partB/eta_mlflow.py shadow                   # needs the two servers below
  python partB/eta_mlflow.py alias-check              # moves prod, queries :5101, restores
      mlflow models serve -m models:/eta-model@prod      -p 5101 --env-manager local
      mlflow models serve -m models:/eta-model@candidate -p 5102 --env-manager local

Tracking URI comes from MLFLOW_TRACKING_URI (default sqlite:///mlflow.db).
"""
import inspect
import math
import os
import sys
import time
from importlib.metadata import version as pkg_version
from pathlib import Path

import joblib
import mlflow
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
MODEL_NAME = "eta-model"
FEATURES = ["distance_km", "n_stops", "hour", "weekday", "traffic_index", "rain", "weight_kg"]
RUSH_HOURS = [7, 8, 9, 16, 17, 18, 19]
EPS = 1e-9          # tolerance so that a value exactly on a threshold counts as "on" it


def tracking_uri():
    return os.environ.get("MLFLOW_TRACKING_URI", "sqlite:///mlflow.db")


# ---------------------------------------------------------------- B1: pyfunc + registry
class EtaPyfunc(mlflow.pyfunc.PythonModel):
    """Wraps a joblib bundle {model, feature_columns, version}."""

    def load_context(self, context):
        bundle = joblib.load(context.artifacts["bundle"])
        self.model = bundle["model"]
        self.features = list(bundle["feature_columns"])
        self.version = str(bundle["version"])

    def predict(self, context, model_input, params=None):
        X = pd.DataFrame(model_input)[self.features]
        preds = np.round(np.asarray(self.model.predict(X), dtype=float), 1)
        return pd.DataFrame({"eta_minutes": preds, "model_version": self.version})


def _pinned_requirements():
    return [f"{pkg}=={pkg_version(pkg)}"
            for pkg in ("mlflow", "scikit-learn", "pandas", "numpy", "joblib", "cloudpickle")]


def register(data_dir=None):
    """Log v1 and v2 as pyfunc models, register both as eta-model, set aliases. Returns the registry table."""
    from mlflow.models import infer_signature

    data_dir = Path(data_dir or ROOT / "data")
    mlflow.set_tracking_uri(tracking_uri())
    mlflow.set_experiment("eta-serving")
    example = pd.read_csv(data_dir / "eta_fresh.csv")[FEATURES].head(5)

    versions = {}
    for tag in ("v1", "v2"):
        path = data_dir / f"eta_{tag}.joblib"
        # run the wrapper once locally to get a real output example for the signature
        wrapper = EtaPyfunc()
        wrapper.load_context(type("Ctx", (), {"artifacts": {"bundle": str(path)}})())
        signature = infer_signature(example, wrapper.predict(None, example))
        with mlflow.start_run(run_name=f"eta-{tag}"):
            mlflow.log_param("bundle_version", tag)
            mlflow.log_param("estimator", type(wrapper.model).__name__)
            info = mlflow.pyfunc.log_model(
                name="model",
                python_model=EtaPyfunc(),
                artifacts={"bundle": str(path)},
                signature=signature,
                input_example=example,
                pip_requirements=_pinned_requirements(),
                code_paths=[__file__],
                registered_model_name=MODEL_NAME,
            )
        versions[tag] = info.registered_model_version

    client = mlflow.MlflowClient()
    client.set_registered_model_alias(MODEL_NAME, "prod", versions["v1"])
    client.set_registered_model_alias(MODEL_NAME, "candidate", versions["v2"])
    return registry_table()


def registry_table():
    mlflow.set_tracking_uri(tracking_uri())
    client = mlflow.MlflowClient()
    by_version = {}
    for alias, v in client.get_registered_model(MODEL_NAME).aliases.items():
        by_version.setdefault(int(v), []).append(alias)
    rows = []
    for mv in client.search_model_versions(f"name='{MODEL_NAME}'"):
        bundle_version = client.get_run(mv.run_id).data.params.get("bundle_version")
        aliases = sorted(by_version.get(int(mv.version), []))
        rows.append({"version": int(mv.version), "aliases": ",".join(aliases) or "-",
                     "bundle": bundle_version, "run_id": mv.run_id})
    return sorted(rows, key=lambda r: r["version"])


# ---------------------------------------------------------------- B2: gate
def _rel_change(prod_value, cand_value):
    """(cand - prod) / prod; a zero prod value only tolerates a zero candidate value."""
    if prod_value > 0:
        return (cand_value - prod_value) / prod_value
    return 0.0 if cand_value == prod_value else math.inf


def decide(prod, cand, min_rel_gain=0.03, max_p95_ms=10.0, max_slice_regression=0.05):
    """Pure promotion decision.

    prod, cand: dicts with mae, mae_rush, mae_rain, p95_ms.
    Gains and slice regressions are relative to prod (0.05 = 5 %).
    NaN anywhere makes the affected criterion fail.
    """
    gain = -_rel_change(prod["mae"], cand["mae"])
    rush = _rel_change(prod["mae_rush"], cand["mae_rush"])
    rain = _rel_change(prod["mae_rain"], cand["mae_rain"])
    criteria = {
        "mae_rel_gain": {"value": gain, "threshold": min_rel_gain,
                         "pass": bool(gain >= min_rel_gain - EPS)},
        "p95_ms": {"value": cand["p95_ms"], "threshold": max_p95_ms,
                   "pass": bool(cand["p95_ms"] <= max_p95_ms + EPS)},
        "rush_slice_rel_regression": {"value": rush, "threshold": max_slice_regression,
                                      "pass": bool(rush <= max_slice_regression + EPS)},
        "rain_slice_rel_regression": {"value": rain, "threshold": max_slice_regression,
                                      "pass": bool(rain <= max_slice_regression + EPS)},
    }
    return {"criteria": criteria, "promote": all(c["pass"] for c in criteria.values())}


def evaluate(model, df, n_latency=200, warmup=10):
    """MAE overall and on the two slices, plus single-row p95 latency in ms."""
    out = model.predict(df[FEATURES])
    err = np.abs(out["eta_minutes"].to_numpy() - df["eta_minutes"].to_numpy())
    rush = df["hour"].isin(RUSH_HOURS).to_numpy()
    rain = (df["rain"] == 1).to_numpy()

    rows = df[FEATURES]
    for i in range(warmup):
        model.predict(rows.iloc[[i]])
    times = []
    for i in range(n_latency):
        one = rows.iloc[[i]]
        t0 = time.perf_counter()
        model.predict(one)
        times.append((time.perf_counter() - t0) * 1000)
    return {"mae": float(err.mean()), "mae_rush": float(err[rush].mean()),
            "mae_rain": float(err[rain].mean()), "p95_ms": float(np.percentile(times, 95)),
            "n_rows": int(len(df)), "n_rush": int(rush.sum()), "n_rain": int(rain.sum())}


def promotion_gate(**thresholds):
    """Load prod and candidate aliases, evaluate on fresh data (seed 99), and decide."""
    sys.path.insert(0, str(ROOT))
    import eta_data

    mlflow.set_tracking_uri(tracking_uri())
    fresh = eta_data.make_data(2000, seed=99)
    client = mlflow.MlflowClient()
    defaults = {k: p.default for k, p in inspect.signature(decide).parameters.items()
                if p.default is not inspect.Parameter.empty}
    result = {"thresholds": {**defaults, **thresholds}}
    metrics = {}
    for alias in ("prod", "candidate"):
        mv = client.get_model_version_by_alias(MODEL_NAME, alias)
        model = mlflow.pyfunc.load_model(f"models:/{MODEL_NAME}@{alias}")
        metrics[alias] = evaluate(model, fresh)
        result[f"{alias}_version"] = int(mv.version)
    result["prod"], result["candidate"] = metrics["prod"], metrics["candidate"]
    result.update(decide(metrics["prod"], metrics["candidate"], **thresholds))
    return result


# ---------------------------------------------------------------- B3: shadow
def shadow(prod_url="http://127.0.0.1:5101/invocations",
           cand_url="http://127.0.0.1:5102/invocations", n=200):
    """Send the same n single-row requests to both servers (alternating order) and compare."""
    import requests

    rows = pd.read_csv(ROOT / "data" / "eta_fresh.csv")[FEATURES].head(n).to_dict(orient="records")
    session = requests.Session()

    def call(url, row):
        t0 = time.perf_counter()
        r = session.post(url, json={"dataframe_records": [row]}, timeout=10)
        ms = (time.perf_counter() - t0) * 1000
        r.raise_for_status()
        pred = r.json()["predictions"][0]
        return pred["eta_minutes"], pred["model_version"], ms

    for row in rows[:5]:                     # warm-up, not measured
        call(prod_url, row), call(cand_url, row)
    p, c, pv, cv, pms, cms = [], [], set(), set(), [], []
    for i, row in enumerate(rows):
        # alternate which server goes first so neither always gets the warmer caches
        order = [(prod_url, "p"), (cand_url, "c")][:: 1 if i % 2 == 0 else -1]
        for url, who in order:
            y, v, ms = call(url, row)
            if who == "p":
                p.append(y); pv.add(v); pms.append(ms)
            else:
                c.append(y); cv.add(v); cms.append(ms)
    diff = np.abs(np.array(p) - np.array(c))
    return {"n_requests_each": len(rows), "prod_versions": sorted(pv), "cand_versions": sorted(cv),
            "mean_abs_diff_min": float(diff.mean()),
            "pct_diff_gt_10min": float((diff > 10).mean() * 100),
            "max_abs_diff_min": float(diff.max()),
            "prod_p50_ms": float(np.percentile(pms, 50)), "prod_p95_ms": float(np.percentile(pms, 95)),
            "cand_p50_ms": float(np.percentile(cms, 50)), "cand_p95_ms": float(np.percentile(cms, 95))}


def alias_check(prod_url="http://127.0.0.1:5101/invocations"):
    """Point prod at the candidate's version, ask the running prod server, then restore the alias."""
    import requests

    mlflow.set_tracking_uri(tracking_uri())
    client = mlflow.MlflowClient()
    old = client.get_model_version_by_alias(MODEL_NAME, "prod").version
    new = client.get_model_version_by_alias(MODEL_NAME, "candidate").version
    row = pd.read_csv(ROOT / "data" / "eta_fresh.csv")[FEATURES].head(1).to_dict(orient="records")
    client.set_registered_model_alias(MODEL_NAME, "prod", new)
    try:
        moved_to = client.get_model_version_by_alias(MODEL_NAME, "prod").version
        answer = requests.post(prod_url, json={"dataframe_records": row}, timeout=10).json()["predictions"][0]
    finally:
        client.set_registered_model_alias(MODEL_NAME, "prod", old)
    return {"prod_alias_before": int(old), "prod_alias_moved_to": int(moved_to),
            "running_5101_server_answers": answer["model_version"],
            "prod_alias_restored_to": int(client.get_model_version_by_alias(MODEL_NAME, "prod").version)}


def _print_kv(d, indent=""):
    for k, v in d.items():
        if isinstance(v, dict):
            print(f"{indent}{k}:")
            _print_kv(v, indent + "  ")
        else:
            print(f"{indent}{k}: {round(v, 4) if isinstance(v, float) else v}")


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("command", choices=["register", "table", "gate", "shadow", "alias-check"])
    ap.add_argument("--min-rel-gain", type=float)
    ap.add_argument("--max-p95-ms", type=float)
    ap.add_argument("--max-slice-regression", type=float)
    a = ap.parse_args()

    if a.command in ("register", "table"):
        table = register() if a.command == "register" else registry_table()
        print(f"{'version':>7}  {'aliases':<10} {'bundle':<6} run_id")
        for r in table:
            print(f"{r['version']:>7}  {r['aliases']:<10} {r['bundle'] or '-':<6} {r['run_id']}")
    elif a.command == "gate":
        th = {k: v for k, v in (("min_rel_gain", a.min_rel_gain), ("max_p95_ms", a.max_p95_ms),
                                ("max_slice_regression", a.max_slice_regression)) if v is not None}
        _print_kv(promotion_gate(**th))
    elif a.command == "shadow":
        _print_kv(shadow())
    else:
        _print_kv(alias_check())
