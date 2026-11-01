"""eta_ray.py -- Part C: Ray Serve sticky canary for the ETA model.

    import ray; from ray import serve; import eta_ray
    ray.init(num_cpus=2)
    serve.run(eta_ray.build(weight=0.1), name="eta", route_prefix="/")
    # POST http://127.0.0.1:8000/v1/models/eta:predict
    #   {"customer_id": "c-17", "instances": [{...7 features...}]}   (header X-Beta: 1 forces v2)

CPU budget: router 0.25 + prod 2 x 0.25 + candidate up to 3 x 0.25 = 1.5 CPU,
so the whole application fits on a 2-CPU Ray cluster even at max scale.
"""
import hashlib
import time
from pathlib import Path
from typing import List, Optional

import joblib
import pandas as pd
from fastapi import FastAPI, Header
from pydantic import BaseModel, ConfigDict, Field, model_validator
from ray import serve

ROOT = Path(__file__).resolve().parent.parent
REPLICA_CPUS = 0.25
SALT = "eta-canary"          # constant: changing it reshuffles every customer

AUTOSCALING = {
    "min_replicas": 1,
    "initial_replicas": 1,
    "max_replicas": 3,
    "target_ongoing_requests": 2,
    "upscale_delay_s": 10,
    "downscale_delay_s": 120,
}


def bucket(customer_id: str) -> float:
    """Stable position of a customer in [0, 1): same id -> same value in every process and run."""
    digest = hashlib.sha256(f"{SALT}:{customer_id}".encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big") / 2 ** 64


def choose_arm(customer_id: str, weight: float, beta: bool = False) -> str:
    # "bucket < weight" is monotone in weight: raising the weight only moves customers v1 -> v2
    return "v2" if beta or bucket(customer_id) < weight else "v1"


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


class CanaryRequest(BaseModel):
    customer_id: str = Field(min_length=1, max_length=128)
    instances: List[Delivery] = Field(min_length=1, max_length=500)


def _replica_name():
    ctx = serve.get_replica_context()
    rid = getattr(ctx, "replica_id", None)
    return getattr(rid, "unique_id", None) or str(rid or getattr(ctx, "replica_tag", "unknown"))


@serve.deployment(ray_actor_options={"num_cpus": REPLICA_CPUS})
class EtaModel:
    def __init__(self, bundle_path: str, extra_work_ms: float = 0.0):
        bundle = joblib.load(bundle_path)            # once per replica
        self.model = bundle["model"]
        self.features = list(bundle["feature_columns"])
        self.version = str(bundle["version"])
        self.extra_work_ms = extra_work_ms
        self.replica = _replica_name()

    def predict(self, rows: List[dict]) -> dict:
        X = pd.DataFrame(rows, columns=self.features)
        preds = [round(float(p), 1) for p in self.model.predict(X)]
        if self.extra_work_ms > 0:
            time.sleep(self.extra_work_ms / 1000)    # stands in for a heavier model
        return {"predictions": preds, "model_version": self.version, "served_by": self.replica}


api = FastAPI(title="SwiftParcel ETA canary")


# The router only awaits the model call, so it can hold many requests at once; with the
# default limit (5) it would cap the whole app at 5 in-flight requests and starve autoscaling.
@serve.deployment(ray_actor_options={"num_cpus": REPLICA_CPUS}, max_ongoing_requests=64)
@serve.ingress(api)
class Router:
    def __init__(self, prod, candidate, weight: float):
        if not 0.0 <= weight <= 1.0:
            raise ValueError("weight must be in [0, 1]")
        self.arms = {"v1": prod, "v2": candidate}
        self.weight = weight

    @api.post("/v1/models/eta:predict")
    async def predict(self, req: CanaryRequest, x_beta: Optional[str] = Header(default=None)):
        arm = choose_arm(req.customer_id, self.weight, beta=(x_beta or "").strip() == "1")
        rows = [d.model_dump() for d in req.instances]
        out = await self.arms[arm].predict.remote(rows)
        return {**out, "arm": arm}

    @api.get("/healthz")
    def healthz(self):
        return {"status": "ok", "weight": self.weight}


def build(weight=0.1, extra_work_ms=0.0,
          prod_path=ROOT / "data" / "eta_v1.joblib", cand_path=ROOT / "data" / "eta_v2.joblib"):
    prod = EtaModel.options(name="EtaModel_prod", num_replicas=2).bind(
        str(Path(prod_path).resolve()), extra_work_ms)
    cand = EtaModel.options(name="EtaModel_candidate", autoscaling_config=AUTOSCALING,
                            max_ongoing_requests=8).bind(str(Path(cand_path).resolve()), extra_work_ms)
    return Router.bind(prod, cand, weight)
