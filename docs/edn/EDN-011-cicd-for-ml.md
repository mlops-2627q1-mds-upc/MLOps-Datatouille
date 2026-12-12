**Engineering Decision Notebook (EDN) - Entry**

**Milestone:** M5 - Model deployment (CI/CD for ML)

**Activity / Topic (optional):** CI/CD for ML: model diffs on PRs, database tests, container checks, dependency updates, Python version and deployment

**Decision Participants:** All team members

**Decision:** We extend the two-tier CI of EDN-003 with six decisions:

1. **Metrics and params diff as a PR comment.** On PRs from `dev` to `main`, the job "Comprehensive Pre-Production Validation" runs `dvc metrics diff` and `dvc params diff` against the base branch. It posts the result as one sticky PR comment and also writes it to the job summary.
2. **PostgreSQL service container.** On PRs to `dev`, the job "Fast Feedback & Code Integration" starts a throwaway `postgres:16-alpine` container. `TEST_DATABASE_URL` points the PostgreSQL integration tests at it.
3. **Container smoke and latency test.** A new job, `api-image-latency`, runs on PRs from `dev` to `main`. It builds `docker/Dockerfile` and starts the container against a throwaway PostgreSQL and the MLflow Registry. It waits for `/health` and then runs `tests/performance` against the container (REQ-NF-10).
4. **Dependabot.** `.github/dependabot.yml` checks GitHub Actions and pip dependencies every week. Its PRs target `dev`, with at most 3 open PRs per ecosystem.
5. **Python version alignment.** CI, `.python-version` and the README now use Python 3.12. This is the version that trained the registered models and the version of the Docker images.
6. **Manual deployment to Render.** CI does not deploy new releases. After a merge to `main`, a team member deploys the `latest` GHCR image from the Render dashboard.

**Rationale:**
* **Metrics and params diff as a PR comment:** reviewers see how the model changed before `dev` reaches `main`. A sticky comment updates in place, so each push does not add a new comment. The step is informative only. An empty diff or a DVC error gives a warning, not a failed job. A metric gate would need agreed thresholds, and we do not have them yet. The regression tests already block a bad model. *Rejected:* CML, because it adds a new tool for one comment. *Rejected:* a new comment on every push, because it fills the PR with old results. *Rejected:* failing the job on a metric drop, for the threshold reason above.
* **PostgreSQL service container:** the API stores predictions and feedback in PostgreSQL in production. The other tests use SQLite, which does not catch PostgreSQL-specific errors. The PostgreSQL tests skip themselves without `TEST_DATABASE_URL`, so before this change they never ran in CI. A service container is free on GitHub runners, starts in seconds, and is removed after the job. Its credentials are CI-only values, not secrets. *Rejected:* a shared hosted test database, because it needs secrets and parallel runs would write to the same tables. *Rejected:* testing only on SQLite, because it hides the gap with production.
* **Container smoke and latency test on `dev` → `main`:** the unit tests do not prove that the packaged image starts. This job checks the real image: it loads the model from the MLflow Registry, connects to a database, and answers `/health`. Then it measures the latency of `POST /predict` for REQ-NF-10. It runs only on `dev` → `main`, because it needs MLflow secrets and takes minutes. Task PRs stay fast, as EDN-003 asks. It reads the Docker cache of `docker-image.yml` but never writes it, so it does not evict that cache. The latency record is kept as a workflow artifact, not committed. *Rejected:* testing the API only with the FastAPI test client, because it skips the Dockerfile and the startup. *Rejected:* running it on every task PR, because of the time and the secrets. *Rejected:* testing latency against the Render deployment, because Render's free tier sleeps and shares CPU, and each request would write to the production database.
* **Dependabot:** pinned Actions and packages get old, and we do not check them by hand. Dependabot is built into GitHub and needs no secrets. Its PRs target `dev`, so they pass the same CI as any task branch. The limit of 3 open PRs keeps the review load small. *Rejected:* Renovate, because it needs an app install and more config. *Rejected:* manual updates, because we would forget them.
* **Python version alignment:** a pickled model must be loaded with the Python that created it. The registered models were trained with Python 3.12, and the Docker images use 3.12. CI used 3.13, so it did not test what production runs. We now use 3.12 everywhere. *Rejected:* keeping 3.13 and retraining all models, because it costs more and the images would still need a change. *Rejected:* a CI matrix with 3.12 and 3.13, because it doubles CI time and production only runs one version.
* **Manual deployment to Render:** we have little time left, and automatic deployment needs GitHub secrets and Render setup that we do not have yet. An untested deploy step could break production or monitoring. With a manual deploy, we choose when production changes. The trade-off is that a person must deploy and check `/health`. *Rejected:* a `deploy` job that calls the Render API after each push to `main`, for the reasons above. We can add it later.
* **Other small changes in the same work:** a `concurrency` group cancels an old CI run when a new push arrives. The Actions moved to `checkout@v4` and `setup-python@v5`. `docker-image.yml` now also runs when `requirements-api.txt` changes. The branch name in the source-branch check is read from an env variable, not written into the script.

**AI Involvement:**

[ ] No AI involvement

[ ] Information seeking

[ ] Alternative generation

[x] Alternative assessment

[x] Recommendation

[ ] Solution generation

[ ] Other: \_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_

**Response to AI:** If AI was involved, select one.

[ ] Accepted

[x] Accepted with modifications

[ ] Rejected

[ ] Used as input for further analysis

[ ] Other: \_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_

**Assessment of the AI Contribution:** We used AI to compare the alternatives above and to recommend one option per decision. We kept the recommended options. We changed details to fit our workflow (EDN-003): the heavy checks run only on `dev` → `main`, the metrics diff never fails the job, and Dependabot targets `dev`, not `main`.

**AI Interaction Evidence (optional):**

**Other Evidence (optional):** Branch `feat/157-cicd-for-ml`. Files: `.github/workflows/ci-pipeline.yml`, `.github/workflows/docker-image.yml`, `.github/dependabot.yml`, `.python-version`, README sections 7 and 10.
