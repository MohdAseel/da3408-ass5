# Module 4 Assignment 5: SwiftParcel ETA service

## Machine and software

- **Machine:** Ubuntu 26.04.1 LTS (kernel 6.18, WSL2) on a laptop with an Intel Core i7-13700H (6 performance + 8 efficiency cores, 20 logical CPUs). The Linux VM sees 20 vCPUs and 7.6 GB of RAM.
- **Software:** Python 3.14.4 (the Ubuntu system Python) in a venv. fastapi 0.162.0, uvicorn 0.54.0, pydantic 2.14.2, scikit-learn 1.9.1, pandas 3.1.0, numpy 2.5.4, mlflow 3.17.2, ray 2.59.0.
- The load generator and the servers ran on the same machine.
- `eta_data.py` and `load_test.py` are the provided starter files, used unchanged. No code from the lecture notebooks is reused.
- **Reproducing the results:** `bash run_all.sh` rebuilds the data and every result file from scratch (about 15 minutes). `README.md` lists each step on its own.

---

## Part A: REST service

### A1 design notes (`partA/eta_app.py`)

- **Model loading.** The model is loaded once, at import, from `ETA_MODEL` (default `data/eta_v1.joblib`).
  - The estimator is the module-level variable `model`. The endpoint looks it up at call time, so a monkeypatched `model` is used.
  - If the relative default path does not exist from the current directory, the path is also tried relative to the submission root.
- **Validation.** Pydantic models with `extra="forbid"` and `allow_inf_nan=False` enforce the input ranges.
  - The `weight_kg` lower bound is exclusive (`gt=0`).
  - Batch size 1-500 is checked with `min_length`/`max_length`.
  - The infeasibility rule (`distance_km > 150` and `n_stops > 20`) is a model validator. It returns a 422 with the same `validation_failed` body; its `msg` contains "infeasible".
  - Malformed JSON also returns `validation_failed`.
  - In error details, `field` is a dotted path such as `instances.1.hour`.
- **Middleware.** One middleware does three things:
  - Reads or creates the request id.
  - Sets `X-Request-ID` on every response, including 404s and errors.
  - Records the metrics.
- **Metrics.** Written by hand (about 40 lines) rather than adding a dependency.
  - The histogram has an explicit 0.08 s bucket so that the SLO can be read straight off it.
  - Paths that do not match a route are counted as `path="other"`, so random URLs cannot add new label values.
- **Errors.** If inference raises, the error is logged server-side with the request id. The client gets `{"error": "internal_error", "request_id": ...}` and nothing else.

### A2 tests (`partA/test_eta_app.py`)

- There are 17 test cases (11 functions, one parametrized with 7 invalid inputs).
  - Invalid inputs: out of range, wrong type, missing field, exclusive bound.
  - Also covered: malformed JSON, the cross-field rule (including that each condition alone and the 150.0 boundary are accepted), 0/500/501 rows, id echo and generation on success and on error, metrics, healthz, and the monkeypatched 500 (status, header, and that no internal text leaks).
- To check that the tests fail when behaviour breaks, I applied 8 small mutations to the service and re-ran them:
  - Removing the cross-field rule, counting `/metrics`, reversing batch order, ignoring the client id, raising the batch limit, allowing `weight_kg=0`, or renaming `details` each made at least one test fail.
  - The one mutation that passed re-raised the inference error into the middleware. That still gives the same generic 500, so the behaviour had not actually changed.

### A3 load test

**Method.**
- Server: v1, one uvicorn worker, `--no-access-log`. Client: `load_test.py`, batch 1, 4 s per level.
- `partA/bench.py` reads the CPU layout from `/sys`, takes one hyperthread per physical core, and does the following:
  - Pins the server to two cores (CPUs 0 and 2).
  - Pins the load generator to four other cores (4, 6, 8, 10), so the two do not compete for a core.
  - Runs one discarded warm-up, then 5 repeats.
- The tables show the median and range over the 5 repeats.
- **Why 5 repeats.** Under WSL2 the vCPUs are not tied to the host's fast or slow cores, so single runs vary. Some repeats dip to around 370-400 rps when the hypervisor moves a vCPU. An earlier 3-repeat run was noticeably noisier, so I raised it to 5.

| concurrency | rps (median) | rps range | p50 ms | p95 ms (range) | p99 ms | errors | N/X ms |
|---:|---:|---|---:|---|---:|---:|---:|
| 1  | 431.5 | 379-448 | 2.3  | 2.9 (2.8-3.9)   | 3.6   | 0 | 2.3 |
| 2  | 489.2 | 481-494 | 3.9  | 5.7 (5.6-5.9)   | 6.7   | 0 | 4.1 |
| 4  | 485.0 | 402-498 | 7.8  | 12.5 (12.3-14.6) | 16.2 | 0 | 8.2 |
| 8  | 491.0 | 368-503 | 15.5 | 24.6 (24.4-34.7) | 31.6 | 0 | 16.3 |
| 16 | 486.8 | 406-513 | 31.5 | 47.4 (45.3-54.7) | 63.5 | 0 | 32.9 |
| 24 (extra) | 476.2 | 385-507 | 49.1 | 70.0 (65.6-95.2) | 79.6 | 0 | 50.4 |
| 32 (extra) | 488.8 | 442-507 | 63.6 | 92.8 (85.6-107.2) | 112.0 | 0 | 65.5 |

**Saturation.** The load test is closed-loop, so Little's law holds as concurrency N = throughput X × mean latency W.

- **The data agree with Little's law.** The last column is the predicted latency W = N/X. It matches the measured p50 at every level, e.g. 16.3 vs 15.5 ms at c = 8 and 32.9 vs 31.5 ms at c = 16.
- **Estimated knee.**
  - The highest throughput is X_max ≈ 490 rps, so the server spends about 1/490 ≈ 2.0 ms on each request.
  - An unloaded request takes W_0 ≈ 2.3 ms end to end.
  - The knee is at N* = X_max × W_0 ≈ 1.1 requests in flight.
- **What happens above the knee.**
  - From c = 2 upward, throughput stays at 485-491 rps.
  - Latency grows linearly with N (W ≈ N / 490).
- **Conclusion:** the service saturates at about c = 2, at roughly 490 rps. Beyond that, extra clients only wait in the queue.
- **Why one worker caps out:** it is one Python process, so request handling is bound to about one core by the GIL.

**Capacity under p95 ≤ 80 ms.**
- **c = 16:** every one of the 5 runs met the SLO (worst p95 54.7 ms).
- **c = 24:** the median p95 was 70 ms, but one run reached 95 ms.
- **c = 32:** every run broke the SLO.
- Capacity is therefore set by the throughput ceiling, about **480 rps per worker**, reached with up to about 16-20 requests in flight; c = 24 is already marginal.
- **Caveat:** this closed-loop test cannot overload the server, because each client waits for its reply. With open-loop traffic, any steady rate above about 490 rps would grow the queue without limit and break the SLO no matter how many clients there are.

**Batch 1 vs 100 at concurrency 1** (separate runs, median of 5):

| batch | rps | ms per request | ms per row |
|---:|---:|---:|---:|
| 1   | 441.0 | 2.27 | 2.27 |
| 100 | 354.0 | 2.82 | 0.028 |

- A row in a batch of 100 is about 80 times cheaper.
- Most of the 2.3 ms is fixed per-request cost: the TCP round trip, HTTP parsing, routing and middleware, building one DataFrame, sklearn's input checks, and serialising the response.
- The 99 extra rows add only 0.55 ms, about 5.6 µs per row, for pydantic validation of seven fields and one more row in the vectorised `predict`.
- So callers with many deliveries (route planning, dispatch screens) should send batches.

**Change for 2× capacity: `uvicorn --workers 2`.**
- Same two pinned cores, same client.
- Reasoning: the single worker is limited by the GIL to one core, and the server had a second pinned core it could not use. A second worker process gets its own interpreter and GIL, and the kernel spreads the accepted connections across both.

| concurrency | 1 worker rps | 2 workers rps (range) | 2 workers p95 ms |
|---:|---:|---|---:|
| 1  | 431.5 | 426.5 (383-459) | 2.8 |
| 2  | 489.2 | 664.0 (474-702) | 4.1 |
| 4  | 485.0 | 747.5 (670-769) | 8.1 |
| 8  | 491.0 | 897.5 (792-924) | 13.6 |
| 16 | 486.8 | 946.2 (837-983) | 25.6 |

- **Result:** peak throughput rose from 491 to 946 rps, **1.93×, so the change roughly doubled capacity.** p95 at c = 16 fell from 47 to 26 ms.
- **The second worker only helps once there is a queue.** At c = 1 nothing changes, and it takes about c = 8 before the second core is kept busy.
- **The client was not the limit.** I ran two separate load-generator processes (c = 8 each, total 16, on different cores). Their combined throughput was about 500 rps with 1 worker (5 repeats: 491-511) and about 975 rps with 2 workers (955-998), the same as with one client.

**Why p95/p99 and not the mean.** The mean hides the tail: at c = 16 the median was 32 ms but the slowest 1 % took 64 ms or more, and those slow requests are the ones customers notice and that time out upstream. Percentiles map directly to an SLO statement ("95 % of requests under 80 ms"), and because one page often makes several calls, a user hits the p99 far more often than 1 % of the time.

---

## Part B: MLflow

### B1 registry

- **Wrapper.** `EtaPyfunc` loads the joblib bundle from a logged artifact. It returns a DataFrame with `eta_minutes` (rounded to 1 decimal) and `model_version`.
- **Logging.** Each model is logged with:
  - a signature inferred from five real rows and the wrapper's own output,
  - those five rows as the input example,
  - pinned `pip_requirements` (exact installed versions of mlflow, scikit-learn, pandas, numpy, joblib and cloudpickle),
  - `code_paths` set to the module itself.
- The tracking store is SQLite (`sqlite:///mlflow.db`, or `MLFLOW_TRACKING_URI`).

| version | alias | bundle |
|---:|---|---|
| 1 | prod | v1 (Ridge) |
| 2 | candidate | v2 (GradientBoosting) |

### B2 promotion gate

- **`decide()`** is pure: it does no I/O and does not mutate its inputs.
  - It returns each criterion's value, threshold and pass flag, so a NO-GO says why.
  - A value exactly on a threshold passes ("at least" / "at most"). A 1e-9 tolerance stops float error from flipping that, e.g. 12 × 1.05 = 12.600000000000001.
  - NaN in any metric fails the criterion.
- **Assumption.** The spec does not say whether `max_slice_regression` is absolute or relative. I read it as relative (0.05 = 5 % worse than prod on that slice), like `min_rel_gain`. As an absolute value, 0.05 min (3 seconds) would be noise for MAEs of 6-20 min.
- **`promotion_gate()`** loads both aliases through the registry and evaluates them on `make_data(2000, seed=99)`.
  - Rush hours are 7-9 and 16-19 (571 rows); rain rows: 994.
  - p95 is measured over 200 single-row `pyfunc.predict` calls after 10 warm-up calls.
- **`test_gate.py`** has 19 test cases. They include exact, just-inside and just-outside cases for each threshold (gain 3.0/3.1/2.9 %, p95 10.0/9.99/10.01 ms, both slices at +5.0/+4.9/+5.1 %), a good-overall-but-bad-slice case, all-fail, NaN, custom thresholds, and purity.

| | prod (v1) | candidate (v2) |
|---|---:|---:|
| MAE (min) | 11.96 | 6.10 |
| MAE rush hour | 19.68 | 8.58 |
| MAE rain | 11.62 | 6.29 |
| single-row p95 (ms) | 2.2 | 2.3 |

- **Default thresholds:** all four criteria pass (gain 48.9 %, rush slice −56 %, rain slice −46 %, p95 2.3 ms), so `promote = True`.
- **With `min_rel_gain=0.60`:** only the MAE criterion fails (48.9 % < 60 %), so `promote = False`.
- Full output: `partB/gate_output.txt`.

### B3 shadow comparison

- Both servers were run with `mlflow models serve --env-manager local` (prod on 5101, candidate on 5102).
- The same 200 rows of `eta_fresh.csv` were sent one row per request, alternating which server went first.
- Results:
  - (i) mean absolute difference: **9.48 min** (largest 51.7 min);
  - (ii) **35.0 %** of requests differed by more than 10 min;
  - (iii) p95 latency: **prod 5.8 ms, candidate 5.7 ms**.

**Decision: promote v2, through a canary rather than a direct alias flip.**
- **The disagreement is mostly v1 being wrong.** Large disagreement is expected: on the same fresh data, v1's MAE is twice v2's, and 2.3 times v2's in rush hour.
- **v2 wins everywhere and costs nothing in latency.** It is better overall and on both slices, by margins far beyond the thresholds.
- **v1 has a defect.** The smoke test in Part D found that v1 predicts negative ETAs for short trips; v2 does not.
- **Offline is not live.** The 35 % of customers whose ETA moves by more than 10 minutes is a visible product change. A sticky 10 % canary with the abort criteria from Part D confirms the offline result on live traffic first.

**Why moving an alias does not change a running server.**
- `models:/eta-model@prod` is resolved to a concrete version once, when the server starts. The server downloads that version's files and keeps the model in memory, and it never asks the registry again.
- `eta_mlflow.py alias-check` tests this directly: with the :5101 server running, it moves `prod` to version 2, queries the server, then restores the alias. The server still answered `v1` (see the end of `shadow_output.txt`).

**Two ways to pick up a new version without dropping requests:**
1. **Blue-green or rolling replacement.** Start a new server process that resolves the alias (now v2). Run the smoke test against it. Switch the load balancer to it, let the old server drain its in-flight requests, then stop it. Ray Serve's redeploy does the same replica by replica.
2. **In-process hot reload.** A background thread polls the registry for the alias's version. When the version changes, it loads the new model completely, then swaps the module's model reference in one assignment. Requests already running finish on the old object; new requests use the new one.

---

## Part C: Ray Serve sticky canary

### C1 design (`partC/eta_ray.py`)

- **Deployments.** `EtaModel` loads its bundle once in `__init__`. It is deployed twice:
  - `EtaModel_prod` with `num_replicas=2`;
  - `EtaModel_candidate` with `autoscaling_config` (min 1, max 3).
- **Router.** The FastAPI ingress `Router` validates the request (same rules as Part A, plus `customer_id` of 1-128 characters). It calls the chosen arm through its deployment handle and adds `"arm"` to the response.
- **Customer bucketing.** `bucket(id)` is the first 8 bytes of `sha256("eta-canary:" + id)`, scaled to [0, 1). A customer goes to v2 if `bucket < weight`, or if the request carries `X-Beta: 1`.
  - This is deterministic in every process.
  - Raising the weight can only move customers from v1 to v2, never back.
- **CPU.** Every replica reserves `num_cpus=0.25`. At maximum scale that is 0.25 × (1 + 2 + 3) = 1.5 CPU, which fits on a 2-CPU Ray with room for the Serve controller and proxy.
- **Router concurrency (`max_ongoing_requests=64`).** The router only awaits the model call, so it can hold many requests at once.
  - With Ray Serve's default of 5, the whole app could not have more than 5 requests in flight.
  - In an earlier run with the default, the autoscaling demo only ever reached 2 candidate replicas.
- **`build(weight, extra_work_ms)`.** `extra_work_ms` adds a sleep inside `predict`, standing in for a heavier model; it is used for the autoscaling demo.

### C2 verification (`partC/verify_ray.py`, output in `verify_output.txt`)

The script runs on `ray.init(num_cpus=2)`. Every response is also checked for `model_version == arm`.

- (a) 1000 customer ids at weight 0.2 put **20.3 %** on v2, which passes.
- (b) 200 customers called a second time: 0 changed arm.
- (c) Redeploy: `serve.delete` and then `serve.run` of the identical app. All replica ids were new (new processes), and 0 of 200 customers changed arm.
- (d) Raising the weight from 0.2 to 0.5 gave a share of 50.5 %. 302 customers moved v1→v2 and **0 moved v2→v1**.
- (e) `X-Beta: 1` on 50 customers that are on v1 sent all 50 to v2. The same customers without the header stayed on v1.
- **Optional demo (`--autoscale-demo`):** weight 1.0, 50 ms extra work, 16 clients. The candidate stayed at 1 replica for 20 s, was at 3 by about 25 s, and was still at 3 when the load stopped (downscale waits 120 s).

### C3 short answers

1. **Why not `hash()`.**
   - Python salts `hash()` of `str` with a random value per process (`PYTHONHASHSEED`, on by default since Python 3.3). So the same `customer_id` lands in a different bucket in each router replica and after every restart or redeploy, which breaks stickiness and checks (b)-(d).
   - Evidence from `verify_output.txt`: in six fresh interpreters, `hash('cust-00001') % 100` was 15, 70, 97, 41, 43 and 82, so the customer would be on v2 in one process and on v1 in the other five.
   - Its value can also differ between Python builds and platforms. A cryptographic hash such as SHA-256 is stable everywhere and spreads ids evenly.
2. **Why stickiness matters.**
   - *Product:* a customer who refreshes the app must not see the ETA jump between the two models. They differ by more than 10 minutes on 35 % of requests (B3), and a changing promise looks like a broken one.
   - *Analysis:* the experiment's outcomes (complaints, cancellations, repeat orders, realised accuracy) are measured per customer. Each customer therefore has to be exposed to exactly one arm. If customers are mixed, the effect is diluted, outcomes cannot be attributed to one arm, and the variance is wrong because one customer's requests are not independent. Stable assignment also lets the weight be ramped without anyone flipping back.
3. **Autoscaling parameters.**
   - `target_ongoing_requests=2`: one model call takes about 2-3 ms in the replica. Two in flight per replica keeps the queueing delay at a few milliseconds, far below the 80 ms SLO.
   - `upscale_delay_s=10`: reacts to sustained load within seconds (about 25 s end to end in the demo, including replica start-up) but ignores bursts shorter than 10 s.
   - `downscale_delay_s=120`: longer, so that traffic that rises and falls every minute does not make replicas start and stop repeatedly.
   - `max_replicas=3`: set by the CPU budget (1.5 of 2 CPUs at maximum). A 10 % canary normally needs one replica; three covers a ramp to about 50 %. `min_replicas=1` keeps the canary warm.

---

## Part D: release gate

### D1 smoke test (`partD/smoke_eta.py`)

The script runs nine checks. It exits 0 only if all of them pass. A check that crashes or times out counts as a failure.

1. `/healthz` is OK and reports the expected version.
2. A valid 2-row batch gives 200, the expected version, 2 finite predictions, and the X-Request-ID echoed.
3. Predictions on a 12-row grid are in a plausible range, 0 < ETA ≤ 1440 min.
4. Sanity: a longer distance does not give a shorter ETA (2-120 km sweep).
5. Sanity: heavier traffic does not give a shorter ETA (0-1 sweep).
6. Sanity: more stops do not give a shorter ETA (1-40).
7. Out-of-range input gives 422.
8. An infeasible delivery gives 422 containing "infeasible".
9. Single-row p95 over 100 requests is at most `--max-p95-ms`.

Results against the Part A server (`partD/smoke_output.txt`):

| server | expect | result |
|---|---|---|
| v2 | v2 | 9/9, exit 0 (GO) |
| v1 | v1 | 8/9, exit 1: **v1 predicts −11.2 min** for a 1 km, 1-stop, zero-traffic delivery |
| v1 | v2 | 6/9, exit 1 (wrong version detected) |
| v1 | v1, `--max-p95-ms 1` | 7/9, exit 1 (latency check works) |

- **The negative ETA is a real flaw of the linear v1 model.** It extrapolates below zero for very short trips.
- On the fresh data, 1 of 2000 v1 predictions is ≤ 0, while the true minimum is 13.6 min; v2's minimum is 13.9.
- The service does not clamp predictions. Clamping would hide the model problem; the gate is meant to show it.

### D2 abort criteria for a 10 % canary of v2

Every rule compares the v2 arm with the v1 arm over the same window. A rule is only evaluated once the window holds enough requests.

| # | metric | abort if | window |
|---|---|---|---|
| 1 | 5xx rate on the v2 arm | > 1 %, or > 2× the v1 rate | rolling 5 min, at least 200 v2 requests |
| 2 | p95 latency of the v2 arm | > 80 ms (SLO), or > 1.5× v1's p95 | 5 consecutive 1-min windows |
| 3 | share of v2 predictions ≤ 0 or > 600 min | > 0.1 % | rolling 15 min |
| 4 | realised MAE on completed deliveries (v2 vs v1 arm), overall and rush hour | v2 more than 5 % worse than v1 on either | rolling 24 h, at least 300 completed deliveries per arm |

- **Rule 3** catches broken predictions within minutes, before the accuracy data arrives.
- **Rule 4** is the real quality check but needs deliveries to finish. That is why the canary should run for at least a day before the weight goes up.

---

## Not tested / limitations

- **Platform.** All submitted results come from Ubuntu 26.04 under WSL2. Not tested on bare-metal Ubuntu: absolute latency and throughput will differ there, and the run-to-run noise should be lower. The A3 conclusions (saturation near c = 2, about 2× from a second worker) should hold, but the numbers have to be re-measured.
- **Python versions.** Only Python 3.14 was used on Linux. Not tested with 3.10-3.13.
- **MLflow environments.** The servers were run with `--env-manager local`. The pinned `pip_requirements` were written into the models but never installed into a fresh virtualenv or conda env.
- **Not load-tested.** The MLflow servers and the Ray app were not load-tested with `load_test.py`. Their only latency numbers are the single-threaded shadow p95 and the 60 s autoscaling demo.
- **Ray CPU limits.** The fractional `num_cpus` are scheduling reservations. I did not measure actual per-replica CPU use (Ray does not cap it). Multi-node Ray was not tested.
- **Smoke test scope.** The smoke test was run against the Part A server only, not against the Part B or C servers.
- **Abort criteria.** These are a proposal; no monitoring or alerting was set up.
- **CPU pinning.** `bench.py` picks cores from `/sys`. Inside WSL2, pinning fixes the vCPUs but not which physical cores the host runs them on.
