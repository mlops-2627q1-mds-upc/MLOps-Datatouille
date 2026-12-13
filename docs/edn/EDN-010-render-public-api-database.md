**Engineering Decision Notebook (EDN) - Entry**

**Milestone:** M4: API

**Activity / Topic (optional):** Hosting of the public API and of the PostgreSQL database.

**Decision Participants:** All team members.

**Decision:** Deploy the FastAPI service as a Render web service, built as a Docker image of `docker/Dockerfile` with Python 3.12, and store the predictions and the feedback in a managed PostgreSQL database on Render.

**Rationale:** Render assigns the service a public HTTPS endpoint, so the API is reachable from outside without an additional tunnel, which the UPC Virtech machine does not provide. The service is redeployed automatically from the repository, and the database is managed by the platform. The team also wished to gain experience with platforms that were new to its members. The free tier provides 512 MB of RAM and 0.1 vCPU, which is sufficient for the public API. Render suspends inactive services, so the first request after a suspension can take 50 seconds or more. Its free PostgreSQL databases expire and have no backups.

**AI Involvement:** Select all that apply.

[ ] No AI involvement

[x] Information seeking

[ ] Alternative generation

[x] Alternative assessment

[ ] Recommendation

[ ] Solution generation

[ ] Other: ______________________

**Response to AI:** If AI was involved, select one.

[ ] Accepted

[x] Accepted with modifications

[ ] Rejected

[ ] Used as input for further analysis

[ ] Other: ______________________
