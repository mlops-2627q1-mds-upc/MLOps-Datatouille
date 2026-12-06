# Monitoring stack

Prometheus + Grafana for the API resources, and a monitoring job (`src/monitoring`) that checks
the model with Alibi Detect and the user feedback.

```
API (:8080/metrics) ──┐
                      ├─> Prometheus (:9090) ─> Grafana (:3000)
monitor (:8001) ──────┘
   ^ reads PostgreSQL (predictions + feedback), read-only
```

| Source | What it shows | Metrics |
|---|---|---|
| API `/metrics` | Resources and traffic | `http_requests_total`, `http_request_duration_seconds`, `spam_predictions_total`, `process_cpu_seconds_total`, `process_resident_memory_bytes` |
| `monitor` | Model health | `imap_monitor_drift_detected`, `imap_monitor_drift_p_value`, `imap_monitor_performance`, `imap_monitor_spam_ratio` |

## What the model checks do

Every `MONITORING_REFRESH_SECONDS` (60) the job reads the last `MONITORING_WINDOW_SIZE` (500)
predictions and compares them with the test split of the dataset:

* **Input drift** (`KSDrift`): Kolmogorov-Smirnov test on characters, words and URLs per message.
* **Label drift** (`ChiSquareDrift`): share of predicted spam against the reference.
* **Performance**: accuracy, precision, recall and F1 on the user feedback (spam is the positive
  class). Feedback is biased toward mistakes, so read it as a trend, not as the true accuracy.

With fewer than 30 predictions (drift) or 30 feedback entries (performance) a check shows "no
data" instead of a verdict. Alert level: p-value below 0.05 after Bonferroni correction.
Thresholds and sizes are in `src/monitoring/settings.py` and can be overridden in `.env`.

## Run it

1. Build the reference once, from the root of the repo (needs `dvc pull` for `data/dataset/`):
   ```bash
   python -m src.monitoring.reference
   ```
2. Configure and start (the monitor reads the same PostgreSQL as the API):
   ```bash
   cd infra/monitoring
   cp env.example .env        # set DATABASE_URL and GRAFANA_ADMIN_PASSWORD
   docker compose up --build
   ```
3. Start the API so that Prometheus can scrape it. By default Prometheus looks for it on
   port 8080 of the host (`docker compose -f docker/compose.yaml up`). Edit `prometheus.yml`
   to scrape another address, such as the public deployment.
4. Open Grafana at http://localhost:3000. The dashboard "IMAP: API and model monitoring" is
   provisioned automatically.

## One-off check without Docker

Needs Python 3.12 and `requirements-monitoring.txt`, installed in its own environment (Alibi
Detect pins `numpy<2`, so do not install it in the project environment):

```bash
python -m src.monitoring.exporter --once   # writes reports/monitoring/report.json
```

Exit status is 1 when drift is detected.
