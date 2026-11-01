"""SwiftParcel ETA service (Part A).

Run:  ETA_MODEL=data/eta_v1.joblib uvicorn eta_app:app --port 8000
      (run from the folder that contains data/, with partA on PYTHONPATH,
       or use `uvicorn --app-dir partA eta_app:app`)
"""
import logging
import os
import threading
import time
import uuid
from pathlib import Path
from typing import List

import joblib
import pandas as pd
from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, PlainTextResponse
from pydantic import BaseModel, ConfigDict, Field, model_validator

log = logging.getLogger("eta_app")

MODEL_PATH = os.environ.get("ETA_MODEL", "data/eta_v1.joblib")
if not os.path.exists(MODEL_PATH) and not os.path.isabs(MODEL_PATH):
    # allow running from inside partA/ as well as from the submission root
    MODEL_PATH = str(Path(__file__).resolve().parent.parent / MODEL_PATH)
bundle = joblib.load(MODEL_PATH)          # loaded once, at import time
model = bundle["model"]                   # tests may monkeypatch this
FEATURES = list(bundle["feature_columns"])
MODEL_VERSION = str(bundle["version"])

MAX_BATCH = 500
REQUEST_ID_HEADER = "X-Request-ID"


# ---------------------------------------------------------------- schema
class Delivery(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    distance_km: float = Field(ge=0.1, le=500)
    n_stops: int = Field(ge=1, le=60)
    hour: int = Field(ge=0, le=23)
    weekday: int = Field(ge=0, le=6)
    traffic_index: float = Field(ge=0, le=1)
    rain: int = Field(ge=0, le=1)
    weight_kg: float = Field(gt=0, le=1000)

    @model_validator(mode="after")
    def check_feasible(self):
        if self.distance_km > 150 and self.n_stops > 20:
            raise ValueError("infeasible delivery: distance_km > 150 with n_stops > 20")
        return self


class PredictRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    instances: List[Delivery] = Field(min_length=1, max_length=MAX_BATCH)


# ---------------------------------------------------------------- metrics
class Metrics:
    """Minimal Prometheus counter + histogram (no external dependency)."""

    BUCKETS = (0.005, 0.01, 0.025, 0.05, 0.08, 0.1, 0.25, 0.5, 1.0, 2.5)

    def __init__(self):
        self._lock = threading.Lock()
        self.requests = {}                          # (path, status) -> count
        self.bucket_counts = [0] * len(self.BUCKETS)
        self.latency_sum = 0.0
        self.latency_count = 0

    def observe(self, path, status, seconds):
        with self._lock:
            key = (path, str(status))
            self.requests[key] = self.requests.get(key, 0) + 1
            for i, le in enumerate(self.BUCKETS):
                if seconds <= le:
                    self.bucket_counts[i] += 1
            self.latency_sum += seconds
            self.latency_count += 1

    def render(self):
        with self._lock:
            lines = ["# HELP eta_requests_total Requests handled, by path and status code.",
                     "# TYPE eta_requests_total counter"]
            for (path, status), n in sorted(self.requests.items()):
                lines.append(f'eta_requests_total{{path="{path}",status="{status}"}} {n}')
            lines += ["# HELP eta_request_latency_seconds Request latency in seconds.",
                      "# TYPE eta_request_latency_seconds histogram"]
            for le, n in zip(self.BUCKETS, self.bucket_counts):
                lines.append(f'eta_request_latency_seconds_bucket{{le="{le}"}} {n}')
            lines.append(f'eta_request_latency_seconds_bucket{{le="+Inf"}} {self.latency_count}')
            lines.append(f"eta_request_latency_seconds_sum {self.latency_sum:.6f}")
            lines.append(f"eta_request_latency_seconds_count {self.latency_count}")
        return "\n".join(lines) + "\n"


metrics = Metrics()
app = FastAPI(title="SwiftParcel ETA", version=MODEL_VERSION)
KNOWN_PATHS = set()   # filled after the routes are declared


def _error(status, body, request_id):
    return JSONResponse(status_code=status, content={**body, "request_id": request_id},
                        headers={REQUEST_ID_HEADER: request_id})


@app.middleware("http")
async def request_id_and_metrics(request: Request, call_next):
    request_id = request.headers.get(REQUEST_ID_HEADER) or str(uuid.uuid4())
    request.state.request_id = request_id
    start = time.perf_counter()
    try:
        response = await call_next(request)
    except Exception:
        log.exception("unhandled error, request_id=%s", request_id)
        response = _error(500, {"error": "internal_error"}, request_id)
    response.headers[REQUEST_ID_HEADER] = request_id
    path = request.url.path
    if path != "/metrics":
        # unknown paths share one label so a scanner cannot blow up the label set
        metrics.observe(path if path in KNOWN_PATHS else "other",
                        response.status_code, time.perf_counter() - start)
    return response


@app.exception_handler(RequestValidationError)
async def validation_failed(request: Request, exc: RequestValidationError):
    details = []
    for err in exc.errors():
        loc = [str(p) for p in err.get("loc", ()) if p != "body"]
        details.append({"field": ".".join(loc) or "body", "msg": err.get("msg", "invalid")})
    return _error(422, {"error": "validation_failed", "details": details},
                  request.state.request_id)


# ---------------------------------------------------------------- routes
@app.post("/v1/models/eta:predict")
def predict(req: PredictRequest, request: Request):
    request_id = request.state.request_id
    try:
        X = pd.DataFrame([d.model_dump() for d in req.instances], columns=FEATURES)
        preds = [round(float(p), 1) for p in model.predict(X)]
    except Exception:
        log.exception("inference failed, request_id=%s", request_id)
        return _error(500, {"error": "internal_error"}, request_id)
    return {"predictions": preds, "model_version": MODEL_VERSION, "request_id": request_id}


@app.get("/healthz")
def healthz():
    return {"status": "ok", "model_version": MODEL_VERSION}


@app.get("/metrics")
def prometheus_metrics():
    return PlainTextResponse(metrics.render(), media_type="text/plain; version=0.0.4")


KNOWN_PATHS.update(r.path for r in app.routes)
