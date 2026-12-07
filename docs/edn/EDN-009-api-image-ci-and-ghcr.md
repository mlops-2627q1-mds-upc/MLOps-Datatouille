**Engineering Decision Notebook (EDN) - Entry**

**Milestone:** M - Deployment (API)

**Activity / Topic (optional):** CI/CD of the API Docker image and image registry

**Decision Participants:** All team members

**Decision:** Build the API image (`docker/Dockerfile`) in a separate workflow, `.github/workflows/docker-image.yml`. On pull requests to `dev` and `main`, only when `src/**` or `docker/**` change, the image is built but never pushed. The image is pushed only on `push` to `main`, which happens only when a PR from `dev` is merged, because direct pushes to `main` are blocked. It is published to GitHub Container Registry (`ghcr.io/<org>/<repo>-api`) with the tags `latest` and `sha-<short>`, using the built-in `GITHUB_TOKEN`. The package is public. Deployment (Render) is manual for now: no deploy hook.

**Rationale:**
* **Build check on PRs (to `dev` and `main`):** a broken Dockerfile or `requirements-api.txt` is detected in the task PR and not after merging to `main`. The path filter avoids image builds for PRs that cannot affect the image. Not building on PRs would postpone failures to the push job.
* **Push only after merging to `main`:** `main` is always deployable (EDN-003), so only validated code produces a published image. Pushing from task or `dev` branches would fill the registry with unvalidated images, and `latest` would not mean "what is in production". Pushing on `v*` tags was considered, but it adds a manual step that a university project does not need.
* **Tags:** `latest` for convenience, `sha-<short>` as an immutable reference to roll back or pin an exact build. `latest` alone cannot be rolled back, because each push overwrites it.
* **GHCR:** it lives next to the code, authenticates with `GITHUB_TOKEN` (no secrets to create or rotate), and its visibility is independent of the repository, so the repository can stay private. Docker Hub would need an extra account and tokens as secrets.
* **Public package:** Render and the FIB virtual machine pull it without credentials. The trade-off is that anyone can read the `src/` code in the image; there are no secrets, models or data in it, since the model is loaded from the MLflow Registry at startup and credentials are passed at runtime. A private package would need a classic Personal Access Token (PAT) with `read:packages` in each consumer.
* **Separate workflow:** `paths:` filters apply to the whole workflow, and merging would add a `push` trigger to `ci-pipeline.yml`, which carries the required checks of `dev` and `main`. A separate file leaves that pipeline unchanged and keeps `packages: write` out of it.
* **No deploy hook yet:** the deployment is manual to keep control of when production changes. Adding it later needs the secret `RENDER_DEPLOY_HOOK_URL` and one extra step.

**AI Involvement:**

[ ] No AI involvement

[x] Information seeking

[] Alternative generation

[ ] Alternative assessment

[x] Recommendation

[ ] Solution generation

[ ] Other: \_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_
