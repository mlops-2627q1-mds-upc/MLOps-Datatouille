**Engineering Decision Notebook (EDN) - Entry**

**Milestone:** M5: Model deployment (CI/CD for ML)

**Activity / Topic (optional):** Model diffs on pull requests, database tests, container checks, dependency updates, Python version and deployment.

**Decision Participants:** All team members.

**Decision:** The two-tier CI of EDN-003 is extended with six decisions. First, on pull requests from `dev` to `main`, the job *Comprehensive Pre-Production Validation* runs `dvc metrics diff` and `dvc params diff` against the base branch, and it publishes the result as one sticky pull request comment and in the job summary. Second, the job *Fast Feedback & Code Integration* starts a throwaway `postgres:16-alpine` container on pull requests to `dev`, and `TEST_DATABASE_URL` points the PostgreSQL integration tests at it. Third, a new job, `api-image-latency`, runs on pull requests from `dev` to `main`. It builds `docker/Dockerfile`, starts the container against a throwaway PostgreSQL and the MLflow Registry, waits for `/health`, and runs the latency tests of `tests/performance` against the container (REQ-NF-10). Fourth, Dependabot checks the GitHub Actions and pip dependencies every week, and its pull requests target `dev`, with at most three open per ecosystem. Fifth, the CI, `.python-version` and the README use Python 3.12. Sixth, the CI does not deploy to Render, which is done manually after a merge to `main`.

**Rationale:** The metrics diff is informative only and never fails the job. An empty diff or a DVC error should not block a change, and a metric gate would need thresholds that the team has not agreed on. The regression tests already block a model that falls below the required quality. A sticky comment updates in place, so the pull request does not accumulate old results. Creating a new comment on every push was rejected, because it fills the pull request with old results, and CML was rejected because it adds a tool for a single comment. The PostgreSQL service container is needed because the production API stores predictions and feedback in PostgreSQL, while the SQLite tests do not detect errors specific to PostgreSQL. Before this change, the PostgreSQL tests skipped themselves in the CI, so they never ran there. A service container is free on the GitHub runners, starts in seconds and is removed after the job, and its credentials are CI-only values, not secrets. A shared hosted test database was rejected, because it needs secrets and parallel runs would write to the same tables. The container test on `dev` to `main` is needed because the unit tests do not show that the packaged image starts. The job checks the real image, which loads the model from the MLflow Registry, connects to a database, answers `/health` and measures the latency of `POST /predict` for REQ-NF-10. It runs only on `dev` to `main`, because it needs the MLflow secrets and takes several minutes, which keeps the task pull requests fast, as EDN-003 requires. It reads the Docker cache written by `docker-image.yml` but never writes it, so it does not evict that cache. The latency record is kept as a workflow artifact and is not committed. Testing the API only with the FastAPI test client was rejected, because it skips the Dockerfile and the startup. Testing against Render was rejected, because the free tier shares its resources, and each request would write to the production database. Dependabot keeps the actions and the packages updated without manual checks, needs no secrets, and its pull requests pass the same checks as any task branch. Renovate was rejected because it needs an application installation and more configuration, and manual updates were rejected because they would be forgotten. The Python version is aligned to 3.12, because a pickled model must be loaded with the Python version that created it. The registered models were trained with Python 3.12, and the Docker images use 3.12, whereas the CI used 3.13 and therefore did not test what production runs. Keeping 3.13 was rejected because it would require retraining all models and changing the images, and a matrix over both versions was rejected because it doubles the CI time, while production runs one version. The deployment is manual, because an untested deploy step could break production or monitoring, and the team wants to choose when production changes. Automatic deployment was not set up, because it requires a deploy hook and a secret that the team did not yet have. The trade-off is that a team member must deploy and check `/health`.

**AI Involvement:** Select all that apply.

[ ] No AI involvement

[ ] Information seeking

[ ] Alternative generation

[x] Alternative assessment

[x] Recommendation

[ ] Solution generation

[ ] Other: ______________________

**Response to AI:** If AI was involved, select one.

[ ] Accepted

[x] Accepted with modifications

[ ] Rejected

[ ] Used as input for further analysis

[ ] Other: ______________________

**Assessment of the AI Contribution:** The AI was used to compare the alternatives and to recommend one option per decision. The team kept the recommended options and changed the details to fit the workflow of EDN-003. The heavy checks run only on `dev` to `main`, the metrics diff never fails the job, and Dependabot targets `dev` instead of `main`.
