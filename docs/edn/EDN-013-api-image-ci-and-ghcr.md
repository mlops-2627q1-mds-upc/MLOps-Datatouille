**Engineering Decision Notebook (EDN) - Entry**

**Milestone:** M5: Model deployment (CI/CD for ML)

**Activity / Topic (optional):** Build and publication of the API image.

**Decision Participants:** All team members.

**Decision:** The API image of `docker/Dockerfile` is built in a separate workflow, `.github/workflows/docker-image.yml`. On pull requests to `dev` and `main`, and only when `src/**` or `docker/**` change, the image is built but never pushed. The image is pushed only on a push to `main`, which happens only when a pull request from `dev` is merged, because direct pushes to `main` are blocked. It is published to the GitHub Container Registry as `ghcr.io/<org>/<repo>-api`, with the tags `latest` and `sha-`*short*, authenticated with the built-in `GITHUB_TOKEN`. The package is public.

**Rationale:** A build check on pull requests detects a broken Dockerfile or `requirements-api.txt` in the task pull request, before the change reaches `main`. The path filter avoids image builds for pull requests that cannot change the image. Without a build on pull requests, these failures would appear only in the push job. GHCR was chosen over Docker Hub because it lives next to the code, authenticates with `GITHUB_TOKEN`, so that no secret has to be created or rotated, and its visibility is independent of the repository. Docker Hub would need an extra account and tokens stored as secrets. The package is public, so Render pulls it without credentials. The trade-off is that anyone can read the source code in the image. The image contains no secrets, models or data, because the model is loaded from the MLflow Registry at startup and the credentials are passed at runtime. A private package would need a classic personal access token with `read:packages` in each consumer. The image is built in a separate workflow, because path filters apply to a whole workflow, and adding a push trigger to `ci-pipeline.yml` would change the pipeline that carries the required checks of `dev` and `main`. A separate file leaves that pipeline unchanged and keeps the `packages: write` permission out of it. There is no deploy hook, so the deployment is manual, as explained in EDN-012. Adding one later would need the secret `RENDER_DEPLOY_HOOK_URL` and one extra step.

**AI Involvement:** Select all that apply.

[x] No AI involvement

[ ] Information seeking

[ ] Alternative generation

[ ] Alternative assessment

[ ] Recommendation

[ ] Solution generation

[ ] Other: ______________________
