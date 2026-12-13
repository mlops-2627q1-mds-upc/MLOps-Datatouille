**Engineering Decision Notebook (EDN) - Entry**

**Milestone:** M4: API

**Activity / Topic (optional):** Web framework of the API and its integration with the MLflow Model Registry.

**Decision Participants:** All team members.

**Decision:** Implement the API with FastAPI, served by Uvicorn, and load the production model from the MLflow Model Registry at startup.

**Rationale:** FastAPI is a well-known framework that works naturally with Python, the language of the whole project. It validates every request and response against Pydantic schemas and generates the OpenAPI specification from the code, which the team uses for the documentation and the Swagger UI. All the features required by the project were available within the framework, so no further technology was needed to implement them. The model is resolved through its alias `production` at startup, which integrates the API with the MLflow Model Registry without an additional component.

**AI Involvement:** Select all that apply.

[x] No AI involvement

[ ] Information seeking

[ ] Alternative generation

[ ] Alternative assessment

[ ] Recommendation

[ ] Solution generation

[ ] Other: ______________________
