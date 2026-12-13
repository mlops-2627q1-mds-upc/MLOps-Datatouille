# Monitoring stack

Prometheus + Grafana for the API resources, and a monitoring job (`src/monitoring`) that checks
the model with Alibi Detect and the user feedback.

```
API (/metrics)  ──────┐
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
3. Prometheus scrapes the API address set in its configuration file. The default configuration, `prometheus.yml`, scrapes the public deployment on Render, so no local API is needed. To scrape an API running on the host instead, set `PROMETHEUS_CONFIG=./prometheus.local.yml`, which points Prometheus at port 8080 of the host (`docker compose -f docker/compose.yaml up`).
4. Open Grafana at http://localhost:3000. The dashboard "IMAP: API and model monitoring" is
   provisioned automatically.

## Deploy on a server (UPC Virtech VM)

The stack can run on a VM that watches the public API on Render. Nothing needs to be exposed to
the Internet: Prometheus and the monitor only make outbound connections (to Render and to
PostgreSQL), and Grafana is opened through the VPN.

1. **Docker.** Check what the VM has (`docker --version`, `free -h`, `sudo -n true`) and
   install Docker Engine with the compose plugin following https://docs.docker.com/engine/install/
   for the OS of the VM. The stack needs about 1 GB of free memory (estimate, not measured).
2. **Code and reference.** Clone the repository, run `dvc pull` and
   `python -m src.monitoring.reference`. Other options are:
   - Downloading `data/dataset/test.csv`
   - Copy `data/monitoring/reference.npz` from another
   machine to the same path on the VM.
3. **Database.** `DATABASE_URL` must be the *external* URL of the PostgreSQL of Render (the
   internal one only works inside Render), and Render must accept connections from the VM
   (allowlist its outbound IP). Use a read-only role: the monitor never writes.
4. **Configuration** in `infra/monitoring/.env`:
   ```
   DATABASE_URL=<external url, read-only role>
   GRAFANA_ADMIN_PASSWORD=<strong password>
   GRAFANA_BIND_ADDRESS=<address of the VPN interface, from `ip -br addr`>
   GRAFANA_BIND_PORT=<port>
   PROMETHEUS_CONFIG=./prometheus.yml
   ```
5. `docker compose up -d --build`, then open `http://<GRAFANA_BIND_ADDRESS>:<GRAFANA_BIND_PORT>` from a machine
   on the VPN.

Notes:
* Grafana is served over plain HTTP, so its password travels unencrypted inside the VPN. If that
  is not acceptable, keep `GRAFANA_BIND_ADDRESS=127.0.0.1` and use `ssh -L 3000:localhost:3000`.
* Prometheus (port 9090) has no authentication and is only published on `127.0.0.1`.
* Scraping keeps the free Render service awake, and the API panels have gaps while it starts.
  See `prometheus.yml`.
* The VM must also allow the chosen port (3000) from the VPN, which Docker does not manage.

The CI workflow `.github/workflows/docker-image-monitor.yml` builds this image on pull requests
that change the monitoring code, and publishes it to
`ghcr.io/<org>/<repo>-monitor` (`latest` and `sha-<short>`) when they reach `main`. The compose
file still builds the image from the repository; to use the published one, replace its `build:`
section by `image: ghcr.io/<org>/<repo>-monitor:latest` (the package must be public, as in
EDN-013).

## One-off check without Docker

Needs Python 3.12 and `requirements-monitoring.txt`, installed in its own environment (Alibi
Detect pins `numpy<2`, so do not install it in the project environment):

```bash
python -m src.monitoring.exporter --once   # writes reports/monitoring/report.json
```

Exit status is 1 when drift is detected.
