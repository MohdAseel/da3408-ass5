"""Tests for eta_app.py.  Run from the submission root:  pytest partA"""
import re
import sys
import uuid
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parent))
import eta_app  # noqa: E402

URL = "/v1/models/eta:predict"
ROW = {"distance_km": 21.3, "n_stops": 10, "hour": 23, "weekday": 6,
       "traffic_index": 0.39, "rain": 1, "weight_kg": 6.2}


def row(**changes):
    return {**ROW, **changes}


@pytest.fixture()
def client():
    return TestClient(eta_app.app)


def test_valid_request(client):
    r = client.post(URL, json={"instances": [ROW]})
    assert r.status_code == 200
    body = r.json()
    assert set(body) == {"predictions", "model_version", "request_id"}
    assert body["model_version"] == eta_app.MODEL_VERSION
    assert len(body["predictions"]) == 1
    p = body["predictions"][0]
    assert isinstance(p, float) and round(p, 1) == p


def test_batch_order_preserved(client):
    rows = [row(distance_km=d) for d in (5.0, 120.0, 40.0, 1.0, 80.0)]
    batch = client.post(URL, json={"instances": rows}).json()["predictions"]
    single = [client.post(URL, json={"instances": [r]}).json()["predictions"][0] for r in rows]
    assert batch == single
    assert len(set(batch)) == len(batch)     # distinct inputs, so a shuffle would be visible


@pytest.mark.parametrize("bad, field", [
    (row(distance_km=0.05), "distance_km"),            # below range
    (row(n_stops=61), "n_stops"),                      # above range
    (row(hour=24), "hour"),
    (row(rain=2), "rain"),
    (row(weight_kg=0), "weight_kg"),                   # bound is exclusive
    (row(traffic_index="heavy"), "traffic_index"),     # wrong type
    ({k: v for k, v in ROW.items() if k != "weekday"}, "weekday"),   # missing field
])
def test_invalid_instance_rejected(client, bad, field):
    r = client.post(URL, json={"instances": [ROW, bad]})
    assert r.status_code == 422
    body = r.json()
    assert body["error"] == "validation_failed"
    assert any(d["field"] == f"instances.1.{field}" for d in body["details"])


def test_malformed_json_is_validation_error(client):
    r = client.post(URL, content=b"{not json", headers={"Content-Type": "application/json"})
    assert r.status_code == 422
    assert r.json()["error"] == "validation_failed"


def test_cross_field_rule(client):
    r = client.post(URL, json={"instances": [row(distance_km=150.5, n_stops=21)]})
    assert r.status_code == 422
    assert "infeasible" in " ".join(d["msg"] for d in r.json()["details"])
    # each condition alone (and the boundary) is still feasible
    for ok in (row(distance_km=150.0, n_stops=21), row(distance_km=150.5, n_stops=20),
               row(distance_km=400, n_stops=3)):
        assert client.post(URL, json={"instances": [ok]}).status_code == 200


def test_batch_size_limits(client):
    assert client.post(URL, json={"instances": []}).status_code == 422
    assert client.post(URL, json={"instances": [ROW] * 501}).status_code == 422
    r = client.post(URL, json={"instances": [ROW] * 500})
    assert r.status_code == 200 and len(r.json()["predictions"]) == 500


def test_request_id_echoed(client):
    r = client.post(URL, json={"instances": [ROW]}, headers={"X-Request-ID": "abc-123"})
    assert r.headers["X-Request-ID"] == "abc-123"
    assert r.json()["request_id"] == "abc-123"


def test_request_id_generated_on_success_and_error(client):
    ok = client.post(URL, json={"instances": [ROW]})
    rid = ok.headers["X-Request-ID"]
    uuid.UUID(rid)                                    # raises if not a UUID
    assert ok.json()["request_id"] == rid

    bad = client.post(URL, json={"instances": []})
    assert bad.status_code == 422
    uuid.UUID(bad.headers["X-Request-ID"])
    assert bad.json()["request_id"] == bad.headers["X-Request-ID"]
    assert bad.headers["X-Request-ID"] != rid

    echoed = client.post(URL, json={"instances": []}, headers={"X-Request-ID": "err-7"})
    assert echoed.headers["X-Request-ID"] == "err-7" and echoed.json()["request_id"] == "err-7"


def _counter(text, path, status):
    m = re.search(rf'^eta_requests_total{{path="{re.escape(path)}",status="{status}"}} (\d+)$',
                  text, re.M)
    return int(m.group(1)) if m else 0


def test_metrics_output(client):
    before = client.get("/metrics").text
    client.post(URL, json={"instances": [ROW]})
    client.post(URL, json={"instances": []})
    text = client.get("/metrics").text
    client.get("/metrics")
    after = client.get("/metrics").text

    assert _counter(text, URL, 200) == _counter(before, URL, 200) + 1
    assert _counter(text, URL, 422) == _counter(before, URL, 422) + 1
    assert _counter(after, "/metrics", 200) == 0          # /metrics is not counted
    assert "# TYPE eta_request_latency_seconds histogram" in text
    buckets = re.findall(r'^eta_request_latency_seconds_bucket{le="([^"]+)"} (\d+)$', text, re.M)
    assert len(buckets) >= 3 and buckets[-1][0] == "+Inf"
    counts = [int(n) for _, n in buckets]
    assert counts == sorted(counts)                         # cumulative
    count = int(re.search(r"^eta_request_latency_seconds_count (\d+)$", text, re.M).group(1))
    assert counts[-1] == count
    assert re.search(r"^eta_request_latency_seconds_sum [0-9.]+$", text, re.M)
    # nothing new was observed by the two /metrics calls in between
    assert re.search(r"^eta_request_latency_seconds_count (\d+)$", after, re.M).group(1) == str(count)


def test_healthz(client):
    r = client.get("/healthz")
    assert r.status_code == 200
    assert r.json() == {"status": "ok", "model_version": eta_app.MODEL_VERSION}
    assert "X-Request-ID" in r.headers


def test_inference_error_is_generic_500(client, monkeypatch):
    class Broken:
        def predict(self, X):
            raise RuntimeError("secret internal detail /opt/models/v1")

    monkeypatch.setattr(eta_app, "model", Broken())
    r = client.post(URL, json={"instances": [ROW]}, headers={"X-Request-ID": "boom-1"})
    assert r.status_code == 500
    assert r.headers["X-Request-ID"] == "boom-1"
    assert r.json() == {"error": "internal_error", "request_id": "boom-1"}
    assert "secret" not in r.text and "RuntimeError" not in r.text
