# Monitoring of the ML component

Decision record: `../edn/EDN-010-monitoring-prometheus-grafana-alibi.md`. Stack setup and server deployment: `infra/monitoring/README.md`.

## 1. Overview

Two monitoring layers:

| Layer | Tooling | Question it answers |
|---|---|---|
| API resources | `prometheus-client` in the API, Prometheus, Grafana | Is the service up, how fast, how loaded, how many errors? |
| Model | Alibi Detect (`KSDrift`, `ChiSquareDrift`), feedback metrics, exported to Prometheus | Do the incoming messages or the predicted labels differ from what the model was validated on? Do users confirm the predictions? |

```
API (:8080/metrics) ──┐
                      ├─> Prometheus (:9090) ─> Grafana (:3000)
monitor (:8001) ──────┘
   ^ reads PostgreSQL (predictions + feedback), read-only
```

Prometheus scrapes two jobs:

| Job | Target | Serves |
|---|---|---|
| `api` | The API `/metrics` (host port 8080, or the public Render deployment) | `http_requests_total`, `http_request_duration_seconds`, `spam_predictions_total`, process CPU and memory |
| `model-monitor` | `monitor:8001/metrics` | `imap_monitor_*`: drift flags and p-values, spam ratio, feedback performance, last run time, errors |

Each process has its own `prometheus_client` registry: the API never exposes `imap_monitor_*` and the exporter never exposes `http_*`. Grafana queries only Prometheus, so one dashboard mixes both.

`generate_latest()` (from `prometheus_client`) serializes every metric of the default registry, including the client's process and GC collectors, to the Prometheus text format. `src/api/metrics.py:render_metrics` wraps it in a `Response`; the exporter serves the same through `start_http_server(EXPORTER_PORT)`.

## 2. Design

| Decision | Why | Trade-off |
|---|---|---|
| Isolate Alibi Detect (`requirements-monitoring.txt`, Python 3.12 image) | `alibi-detect==0.13.0` downgrades `numpy` 2.2.6 to 1.26.4 and changes `scipy` and `pillow`. On Python 3.13 it does not install (`llvmlite==0.42.0` has no wheel). The API image has a separate dependency file too (`requirements-api.txt`). | One more requirements file and image. The Alibi tests are skipped in the main CI. |
| Separate exporter process, read-only on the database | Drift needs a window of past data and heavy dependencies; statistical tests use CPU. A failed check is logged and counted (`imap_monitor_run_errors_total`) and the loop continues. The API image and latency stay untouched. A per-worker registry in the API would also give disagreeing gauges. | One more service. |
| Image only contains `src/config.py`, `src/database/`, `src/monitoring/` | Enforces "monitoring must not import training code": a forbidden import fails at startup. | The package list in the Dockerfile must be updated if monitoring needs another package. |
| Reference = test split of the dataset | What the model was validated on, already versioned with DVC, needs no model. Its texts are anonymized like production texts. | If real traffic differs from the dataset, drift appears from day one (section 6). |
| Three message statistics for input drift (characters, words, URLs) | The input is raw text, so tabular drift does not apply. Cheap, explainable, sensitive to a change in the kind of messages. | Coarse: a change of topic with the same length and URL profile goes unnoticed. |
| Label drift = predicted labels against the reference labels | Detects a change of the spam share without needing user labels. | Cannot tell a change in traffic from a model failure. A small offset is expected for an imperfect model, since the reference uses true labels. |
| Performance from feedback, minimum 30 samples | Only signal of real accuracy; the guard avoids meaningless values. | Feedback is biased toward mistakes: read it as a trend. |
| No `spam_probability` drift | Needs a reference of model scores, which requires loading the model and importing inference code. | The mean probability is plotted but not tested. |
| Settings in `src/monitoring/settings.py`, not `src/config.py` | The DVC training stages depend on `src/config.py`; editing it would mark the models as outdated (same reason as `src/api/settings.py`). | None. |
| Credentials from `infra/monitoring/.env`, not the root `.env` | The monitor receives only `DATABASE_URL`, not the Gemini or cloud keys. | One more file to create. |

### Checks

1. The exporter reads the newest 500 predictions and the newest 1000 feedback entries.
2. **Input drift:** two-sample Kolmogorov-Smirnov test per descriptor (characters, words, URLs) against the reference. Alibi applies a Bonferroni correction, so the alert level is 0.05 across the three features together.
3. **Label drift:** chi-square test of the predicted-spam share against the reference share.
4. **Performance:** spam is the positive class; accuracy, precision, recall and F1 on (predicted, corrected) label pairs. Undefined metrics are `None`, not 0.
5. Below 30 predictions (drift) or 30 feedback entries (performance), the check reports `insufficient_data` and no alert; panels show "no data" (NaN).

### Metrics

* API: `http_requests_total{method,path,status}` (route template as `path`, so cardinality stays bounded; 500 errors are counted), `http_request_duration_seconds`, `spam_predictions_total{label}`, plus `process_cpu_seconds_total` and `process_resident_memory_bytes`.
* Monitor: `imap_monitor_drift_detected{check}` (1/0/NaN), `imap_monitor_drift_p_value{check,feature}`, `imap_monitor_performance{metric}`, `imap_monitor_feedback_samples`, `imap_monitor_predictions_in_window`, `imap_monitor_spam_ratio`, `imap_monitor_mean_spam_probability`, `imap_monitor_last_run_timestamp_seconds`, `imap_monitor_run_errors_total`.

### Code map

| File | Purpose |
|---|---|
| `src/api/metrics.py` | API counters, histogram and middleware; `GET /metrics` is hidden from OpenAPI. |
| `src/monitoring/settings.py` | Window sizes, minimum samples, p-value, paths, port; overridable by environment variable. |
| `src/monitoring/stats.py` | Message descriptors. |
| `src/monitoring/reference.py` | Builds, saves and loads the reference (`python -m src.monitoring.reference`). |
| `src/monitoring/store.py` | Read-only queries on `predictions` and `feedback`. |
| `src/monitoring/drift.py` | `KSDrift` and `ChiSquareDrift` wrappers; Alibi is imported lazily. |
| `src/monitoring/performance.py` | Feedback metrics. |
| `src/monitoring/report.py` | Pure `build_report` and the JSON writer. |
| `src/monitoring/metrics.py` | Prometheus gauges. |
| `src/monitoring/exporter.py` | Loop that serves `/metrics`, or `--once` for a JSON report. |
| `infra/monitoring/` | Dockerfile, compose, Prometheus configs, Grafana provisioning and dashboard. |

## 3. Run it

The monitoring compose does not start the API. The monitor needs the reference file and the database.

1. Build the reference once from the repo root (needs `dvc pull` for `data/dataset/test.csv`):
   ```bash
   python -m src.monitoring.reference     # writes data/monitoring/reference.npz
   ```
   Without it the monitor container exits with `FileNotFoundError`.
2. Start the API (or use the Render deployment):
   ```bash
   docker compose -f docker/compose.yaml up --build
   ```
3. Start the stack:
   ```bash
   cd infra/monitoring
   cp env.example .env     # set the variables described below before starting Compose
   docker compose up --build
   ```
   Set `GRAFANA_ADMIN_PASSWORD` and point `DATABASE_URL` at the same PostgreSQL database as the API. The database must be reachable from inside the monitor container (`localhost` refers to that container). On native Linux Docker Engine, the two Compose projects do not share a network, and the API's PostgreSQL port is bound to the host loopback only. To monitor that local database, configure container-to-container networking first.

Prometheus uses `prometheus.yml` by default, even if the local API is running. Set `PROMETHEUS_CONFIG=./prometheus.local.yml` in `infra/monitoring/.env` to scrape the local API instead.

| File | Target | Scrape interval |
|---|---|---|
| `prometheus.local.yml` | API on the host, port 8080 | 15 s |
| `prometheus.yml` | Public API on Render | 30 s, with a 30 s timeout for cold starts |

Scraping a free Render service counts as traffic and keeps it awake (it suspends after about 15 minutes idle), and while it starts the target is DOWN and the API panels show gaps.

Checks:

* http://localhost:9090/targets: `api` and `model-monitor` are UP.
* In the Prometheus UI at http://localhost:9090/query, query `imap_monitor_last_run_timestamp_seconds`; it updates about every 60 s. Port 8001 is internal to the Compose network.
* http://localhost:3000: dashboard "IMAP: API and model monitoring".
* `docker compose logs monitor`: "Monitoring check failed" means a failed run (also counted in `imap_monitor_run_errors_total`).

Without Docker (Python 3.12 environment with `requirements-monitoring.txt`):

```bash
python -m src.monitoring.exporter --once    # writes reports/monitoring/report.json; exit 1 if drift or error
```

## 4. Demo data

Checks need at least 30 predictions (drift) and 30 feedback entries (performance). Positions 0-14 below are spam, 15-29 are legitimate. Use a fresh database for a clean demo, or send the batch twice for margin (feedback accepts one entry per prediction; a second attempt returns 409).

### 4.1 Send 30 messages

```bash
cat > /tmp/demo_payload.json <<'EOF'
{"texts": [
 "CONGRATULATIONS! You have won a $1000 Walmart gift card. Click http://bit.ly/claim-now to claim your prize today!",
 "URGENT: Your account has been suspended. Verify your identity at http://secure-login.example-bank.xyz within 24 hours or lose access.",
 "Make $5000 a week working from home! No experience needed. Reply YES to start earning today!!!",
 "You've been selected for a free cruise to the Bahamas. Call 555-0199 now to claim your free tickets.",
 "Cheap meds online, no prescription needed. Viagra, Cialis at 90% off. Order at www.pharma-deals.biz",
 "Dear beneficiary, I am a prince with $12,000,000 to transfer. I need your bank details to proceed. Reply urgently.",
 "FINAL NOTICE: Your package could not be delivered. Pay a $1.99 fee at http://parcel-track.top/pay to reschedule.",
 "Hot singles in your area are waiting to meet you! Click here: www.meet-now-dating.com",
 "Lowest mortgage rates ever! You are pre-approved for a $300,000 loan. Apply now at http://loans4u.info",
 "Your PayPal account has been limited. Confirm your password here http://paypa1-security.com/login to restore access.",
 "WIN a brand new iPhone 15! Just answer 3 simple questions. Offer ends tonight! http://free-iphone-win.club",
 "Increase your followers instantly! Buy 10,000 Instagram followers for only $9.99. Visit www.fastfollowers.net",
 "Get rich quick with crypto! Guaranteed 300% returns in 7 days. Join our private group http://t.me/crypto-gold",
 "You owe back taxes. The IRS will issue an arrest warrant unless you call 555-0142 immediately.",
 "Exclusive offer: lose 20 pounds in 2 weeks with this miracle pill. No diet, no exercise! Order www.slimfast-now.org",
 "Hi team, the weekly sync is moved to Thursday at 10:00. Please update your calendars.",
 "Can you send me the slides from yesterday's presentation? I want to review the numbers before the meeting.",
 "Thanks for the dinner last night, we had a great time. Let's do it again soon, maybe at our place next time.",
 "Reminder: your dentist appointment is tomorrow at 3pm. Please call us if you need to reschedule.",
 "I pushed the fix for the login bug to the dev branch. Could you review the pull request when you have a moment?",
 "Mom, I'll be home late tonight, don't wait for me for dinner. I'll grab something on the way.",
 "Attached is the invoice for March. Let me know if anything looks wrong and I will correct it right away.",
 "Happy birthday! Hope you have a fantastic day. Let's grab a coffee this week to celebrate.",
 "The project deadline has been extended by one week. Please submit the final report by next Friday.",
 "Hey, do you still have the book I lent you last month? I need it for my exam preparation.",
 "Meeting notes: we agreed to prioritize the API monitoring, then the retraining pipeline. Action items are in the doc.",
 "Could you please confirm your attendance to the conference? We need the final headcount by Wednesday.",
 "I found a great article on gradient boosting that explains the regularization parameters clearly. Worth a read.",
 "The server maintenance is scheduled for Saturday night. Expect a short downtime between 2 and 3 am.",
 "Just landed in Barcelona, the flight was smooth. I will call you once I get to the hotel."
]}
EOF

curl -s -X POST https://mlops-datatouille-api-latest.onrender.com/predict \
  -H 'Content-Type: application/json' \
  -d @/tmp/demo_payload.json | tee /tmp/demo_response.json | jq '.predictions[] | {prediction_id, label}'
```

### 4.2 Send feedback

True labels by position, with two deliberate "mistakes" (positions 3 and 20) so accuracy and F1 drop below 100%:

```bash
jq -r '.predictions[].prediction_id' /tmp/demo_response.json | nl -v0 | while read i id; do
  if [ "$i" -lt 15 ]; then label=spam; else label=not_spam; fi
  [ "$i" -eq 3 ]  && label=not_spam
  [ "$i" -eq 20 ] && label=spam
  curl -s -o /dev/null -X POST https://mlops-datatouille-api-latest.onrender.com/feedback \
    -H 'Content-Type: application/json' \
    -d "{\"prediction_id\": $id, \"corrected_label\": \"$label\"}"
done
```

### 4.3 Optional: trigger input drift

Long, URL-heavy messages differ from the reference descriptors:

```bash
python3 - <<'EOF' > /tmp/drift_payload.json
import json
msg = ("Check out these links http://a.example/x http://b.example/y http://c.example/z "
       "http://d.example/w " + "lorem ipsum dolor sit amet " * 40)
print(json.dumps({"texts": [msg + str(i) for i in range(60)]}))
EOF
curl -s -X POST https://mlops-datatouille-api-latest.onrender.com/predict -H 'Content-Type: application/json' -d @/tmp/drift_payload.json > /dev/null
```

The window is the latest 500 predictions, so on a database with much older traffic 60 messages may not be enough: use a fresh database or send several batches. After one refresh (about 60 s), `imap_monitor_drift_detected{check="input"}` should become 1. The model may not label every demo message as listed.

## 5. Verification

Run on the current branch:

| Check | Command | Result |
|---|---|---|
| Lint, format, types | `ruff check src tests`, `ruff format --check src tests`, `mypy src` | All pass. |
| CI test command | `pytest tests/unit tests/integration --cov=src --cov-fail-under=80`, with `tests/unit/test_cli.py` and `tests/unit/test_download_dataset.py` ignored | 278 passed, 2 skipped; coverage 86.8 % (limit 80 %). |

The two ignored files fail at collection in the local `.venv` (`datasets` and `huggingface_hub` versions do not match: `ImportError: BucketNotFoundError`). It is an environment problem unrelated to monitoring.

Earlier verification of the monitoring code:

* Detectors with real Alibi Detect (Python 3.12 environment with `requirements-monitoring.txt`): `pytest tests/unit/test_monitoring.py tests/unit/test_monitoring_drift.py --noconftest` gave 19 passed. `--noconftest` is needed because `tests/conftest.py` imports `mlflow`, which that environment lacks. The drift tests are skipped in the main environment.
* End to end on the real `data/dataset/test.csv` with injected drift (120 synthetic predictions, 49 feedback entries, in-memory SQLite): input drift `drift` (p about 1e-26), label drift `drift` (p = 1.6e-07), performance computed on 49 entries.
* Image content: copying only `src/__init__.py`, `src/config.py`, `src/database/` and `src/monitoring/` to an empty folder and importing `src.monitoring.exporter` with `python -I` works. No code in `src/monitoring/` imports `src.modeling`, `src.api` or `src.data`.
* A bug found by running: `ChiSquareDrift(..., categories_per_feature={0: None})` fails; fixed with `{0: [0, 1]}`.

The CI workflow `.github/workflows/docker-image-monitor.yml` builds the monitor image on pull requests that change the files in the image, and publishes it to GHCR on merge to `main`.
