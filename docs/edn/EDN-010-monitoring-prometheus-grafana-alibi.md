**Engineering Decision Notebook (EDN) - Entry**

**Milestone:** M6 - Monitoring

**Activity / Topic (optional):** Monitoring of the API resources (Prometheus + Grafana) and of the model (Alibi Detect drift + feedback performance)

**Decision Participants:** Joel Delgado (approved scope and the use of `infra/monitoring/`). Add the other team members if they reviewed it.

**Decision:** Monitor the system with three pieces, all runnable with one `docker compose up` from `infra/monitoring/`:

1. **API resources:** the API exposes `GET /metrics` (`src/api/metrics.py`, library `prometheus-client`): requests and latency by route template, predictions by label, and the process CPU and memory that the library provides. Prometheus scrapes it and Grafana plots it.
2. **Model monitoring job** (`src/monitoring/`, `python -m src.monitoring.exporter`): every 60 s it reads the last 500 predictions and the feedback from PostgreSQL (read-only) and runs (a) input drift, with Alibi Detect `KSDrift` on characters, words and URLs per message, (b) label drift, with `ChiSquareDrift` on the share of predicted spam, and (c) precision, recall, F1 and accuracy on the user feedback. Results are published as Prometheus gauges. With `--once` it writes a JSON report and exits with 1 if drift is detected.
3. **Reference:** the test split of the dataset (`data/dataset/test.csv`), reduced to a small `.npz` by `python -m src.monitoring.reference`.

Alibi Detect is isolated in `requirements-monitoring.txt` and image containing `src/monitoring.py` and `src/database/`.

**Rationale:**
* **Prometheus + Grafana + Alibi Detect:** Resources are monitored using Prometheus. Prometheus scrapes resource metrics directly from the API and scrapes model performance metrics from a custom exporter that uses Alibi Detect and that we deployed as a separate component. Then, a Grafana dashboard allows easy visualization of all metrics. The scope is kept small: one exporter, one dashboard, no alert manager.
* **Isolated dependencies:** The monitoring exporter is a separated and independent component, so we developed a separated Dockerfile with separated requirements file. The trade-off is another requirements file and a new image to maintain.
* **Separate exporter instead of gauges inside the API:** Related with the previous point, drift needs a window of past predictions and heavy dependencies (numba, scikit-learn 1.9). Putting them in the API would couple its image and its latency to the monitoring. The exporter only reads the database, so the API is unaffected if the monitor fails.
* **Reference = test split, with label drift against the true labels:** the test split is what the model was validated on, it is already versioned with DVC, and it needs no model to be built. A reference of model scores would need the registered model, which would make monitoring import inference code, so there is no `spam_probability` drift test (the mean probability is only plotted). Trade-off: if real traffic differs from the dataset, drift will show from the first day. If that happens, rebuild the reference from the first production traffic.
* **Drift on three simple message statistics:** the model input is raw text, so classic tabular drift does not apply. Characters, words and URLs are cheap, explainable and change when the kind of messages changes. We could also monitor other features drift (e.g. as the emojis count) but we did not because the selected ones already show the potential of our strategy. Also, more advanced techniques could be applied, such as Embedding-based drift (`MMDrift`) detection, but was rejected as it needs a model download and PyTorch or TensorFlow and for time constraints.
* **Performance from feedback:** it is the only signal of real accuracy and the table already exists. Feedback is biased toward mistakes, so the panel is a trend, not an unbiased estimate. Documented in the README of the stack.
* **Guards and thresholds:** a check below 30 samples shows "no data" (`NaN`), not a verdict, because a test on a handful of messages only produces false alarms. Significance is 0.05 with Bonferroni correction across features. Both values are defaults, not tuned, and can be set in `.env`.
* **Why not Evidently or hand-written scipy tests:** the milestone names Alibi Detect, and its detectors already handle the correction and the categorical test. Evidently would add a second heavy dependency for the same result.
* **Bug found by running the detector:** `ChiSquareDrift` rejects `categories_per_feature={0: None}`; the explicit categories `[0, 1]` are needed. The unit tests of the detectors run only where Alibi is installed (they are skipped in the main CI).

**AI Involvement:**

[ ] No AI involvement

[ ] Information seeking

[ ] Alternative generation

[x] Alternative assessment

[ ] Recommendation

[x] Solution generation

[ ] Other: \_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_
