"""Provide a Streamlit client for the public and admin API endpoints."""

import httpx
from pydantic import ValidationError
import streamlit as st

from src.api.schemas import FeedbackResponse, PredictionResponse, PredictionResult, SummaryResponse
from src.api.settings import API_BASE_URL, DEFAULT_SPAM_THRESHOLD, MAX_TEXT_LENGTH, UI_API_TIMEOUT
from src.modeling.predict import NOT_SPAM_LABEL, SPAM_LABEL

LABELS = (SPAM_LABEL, NOT_SPAM_LABEL)
ADMIN_KEY_FIELD = "admin_request_key"
MESSAGE_FIELD = "analysis_message"
SPAM_EXAMPLE = "Congratulations! You won a FREE prize. Claim it now before the offer expires!"
NOT_SPAM_EXAMPLE = "Hi team, can we move tomorrow's project meeting to 10 am?"


class ApiError(RuntimeError):
    """Report an API request or response failure to the UI."""


def _error_detail(response: httpx.Response) -> str:
    """Extract a FastAPI error message without displaying the rejected input."""
    try:
        body = response.json()
    except ValueError:
        return ""
    detail = body.get("detail") if isinstance(body, dict) else None
    if isinstance(detail, list):
        return "\n".join(
            item["msg"]
            for item in detail
            if isinstance(item, dict) and isinstance(item.get("msg"), str)
        )
    return detail if isinstance(detail, str) else ""


def _request(
    method: str,
    path: str,
    *,
    json: dict[str, object] | None = None,
    params: dict[str, int] | None = None,
    api_key: str = "",
) -> object:
    """
    Call the configured API.

    Args:
        method: HTTP method.
        path: API endpoint path.
        json: Optional request body.
        params: Optional pagination parameters.
        api_key: Key to send for a protected endpoint.

    Returns:
        The JSON body, or None for a 204 response.

    Raises:
        ApiError: If the request fails or the API returns invalid JSON.
    """
    try:
        response = httpx.request(
            method,
            f"{API_BASE_URL.rstrip('/')}{path}",
            json=json,
            params=params,
            headers={"X-API-Key": api_key} if api_key else None,
            timeout=UI_API_TIMEOUT,
            follow_redirects=False,
        )
    except (httpx.RequestError, httpx.InvalidURL) as error:
        raise ApiError(f"Could not complete the API request ({type(error).__name__}).") from error
    if not response.is_success:
        detail = _error_detail(response)
        if api_key:
            detail = detail.replace(api_key, "[redacted]")
        status = f"API request failed (HTTP {response.status_code})"
        raise ApiError(f"{status}: {detail}" if detail else f"{status}.")
    if response.status_code == httpx.codes.NO_CONTENT:
        return None
    try:
        return response.json()
    except ValueError as error:
        raise ApiError("The API did not return valid JSON.") from error


def _show_error(error: ApiError | ValidationError) -> None:
    """Display an error without interpreting API text as Markdown."""
    st.error("The request could not be completed.")
    st.text(str(error) if isinstance(error, ApiError) else "Unexpected API response format.")


def _clear_message_result() -> None:
    """Clear results and feedback when the message changes or is resubmitted."""
    st.session_state.pop("message_result", None)
    st.session_state.pop("feedback_sent", None)


def _load_example(text: str) -> None:
    """
    Fill the message box without analyzing the example.

    Args:
        text: Example message to insert.
    """
    st.session_state[MESSAGE_FIELD] = text
    _clear_message_result()


def _show_feedback(prediction: PredictionResult) -> None:
    """
    Ask whether the active prediction is correct and send one answer.

    Args:
        prediction: Classification to confirm or correct.
    """
    if st.session_state.get("feedback_sent"):
        st.success("Feedback submitted.")
        return
    st.write("Is it correct?")
    with st.container(horizontal=True, gap="small"):
        yes = st.button("Yes", key="feedback_yes")
        no = st.button("No", key="feedback_no")
    if not (yes or no):
        return
    opposite_label = NOT_SPAM_LABEL if prediction.label == SPAM_LABEL else SPAM_LABEL
    try:
        response = _request(
            "POST",
            "/feedback",
            json={
                "prediction_id": prediction.prediction_id,
                "corrected_label": prediction.label if yes else opposite_label,
            },
        )
        FeedbackResponse.model_validate(response)
    except (ApiError, ValidationError) as error:
        _show_error(error)
    else:
        st.session_state["feedback_sent"] = True
        st.rerun()


def _submit_message(text: str, *, predict: bool) -> PredictionResult | SummaryResponse:
    """
    Submit one message to the selected public endpoint.

    Args:
        text: Message to analyze.
        predict: Classify the message instead of summarizing it.

    Returns:
        The prediction or summary.

    Raises:
        ApiError: If the request fails or does not return one prediction.
        ValidationError: If the response does not match the API schema.
    """
    if predict:
        response = PredictionResponse.model_validate(
            _request("POST", "/predict", json={"texts": [text]})
        )
        if len(response.predictions) != 1:
            raise ApiError("The API did not return exactly one prediction.")
        return response.predictions[0]
    return SummaryResponse.model_validate(_request("POST", "/summarize", json={"text": text}))


def _show_message_page() -> None:
    """Render the public message form and the latest result."""
    spam_column, not_spam_column = st.columns(2)
    spam_column.button("Spam example", on_click=_load_example, args=(SPAM_EXAMPLE,))
    not_spam_column.button("Not spam example", on_click=_load_example, args=(NOT_SPAM_EXAMPLE,))
    text = st.text_area(
        "Message",
        value="",
        max_chars=MAX_TEXT_LENGTH,
        key=MESSAGE_FIELD,
        on_change=_clear_message_result,
    )
    predict_column, summarize_column = st.columns(2)
    predict = predict_column.button("Predict", type="primary", key="predict_message")
    summarize = summarize_column.button("Summarize", key="summarize_message")
    if predict or summarize:
        _clear_message_result()
        if not text.strip():
            st.warning("Enter a message first.")
            return
        try:
            with st.spinner("Waiting for the API..."):
                st.session_state["message_result"] = _submit_message(text, predict=predict)
        except (ApiError, ValidationError) as error:
            _show_error(error)

    result = st.session_state.get("message_result")
    if isinstance(result, PredictionResult):
        st.subheader("Prediction")
        if result.label == SPAM_LABEL:
            st.error("Spam")
        else:
            st.success("Not spam")
        st.text(f"Confidence: {result.confidence:.1%}")
        _show_feedback(result)
    elif isinstance(result, SummaryResponse):
        st.subheader("Summary")
        st.text(result.summary)


def _prediction_fields() -> dict[str, object]:
    """Collect the fields required to create or replace a prediction record."""
    return {
        "text": st.text_area("Message", max_chars=MAX_TEXT_LENGTH),
        "predicted_label": st.radio("Predicted label", LABELS, horizontal=True),
        "spam_probability": st.number_input("Spam probability", 0.0, 1.0, step=0.01),
        "threshold": st.number_input("Threshold", 0.0, 1.0, DEFAULT_SPAM_THRESHOLD, step=0.01),
        "model_name": st.text_input("Model name"),
        "model_version": st.text_input("Model version"),
    }


def _admin_fields(resource: str, action: str) -> tuple[str, dict[str, object] | None, bool]:
    """Collect the request path, body, and deletion confirmation for an admin action."""
    path = f"/{resource}"
    payload: dict[str, object] | None = None
    confirmed = True
    if action in ("View", "Update", "Delete"):
        record_id = st.number_input("Record ID", min_value=1, step=1)
        path = f"{path}/{record_id}"
    if action in ("Create", "Update"):
        if resource == "predictions":
            payload = _prediction_fields()
        else:
            payload = {"corrected_label": st.radio("Correct label", LABELS, horizontal=True)}
            if action == "Create":
                payload["prediction_id"] = st.number_input("Prediction ID", min_value=1, step=1)
    if action == "Delete":
        label = (
            "Also deletes any feedback linked to this prediction."
            if resource == "predictions"
            else "The linked prediction is kept."
        )
        confirmed = st.checkbox(f"Confirm deletion. {label}")
    return path, payload, confirmed


def _admin_request(
    resource: str, action: str, params: dict[str, int] | None, *, protected: bool
) -> None:
    """Submit an admin operation, clearing the key field on submission."""
    with st.form("admin_request", clear_on_submit=True):
        api_key = (
            st.text_input("Admin API key", type="password", key=ADMIN_KEY_FIELD)
            if protected
            else ""
        )
        path, payload, confirmed = _admin_fields(resource, action)
        submitted = st.form_submit_button(action)
    if not submitted:
        return
    if protected:
        st.session_state.pop(ADMIN_KEY_FIELD, None)
    if protected and not api_key.strip():
        st.warning("Enter the admin API key.")
        return
    if protected and not api_key.isascii():
        st.warning("The admin API key must contain only ASCII characters.")
        return
    if not confirmed:
        st.warning("Confirm the deletion before submitting.")
        return
    method = {"List": "GET", "View": "GET", "Create": "POST", "Update": "PUT", "Delete": "DELETE"}
    try:
        result = _request(method[action], path, json=payload, params=params, api_key=api_key)
        if action == "Delete" and result is None:
            st.success("Record deleted.")
        elif action == "List" and result == []:
            st.info("No records on this page.")
        elif isinstance(result, list if action == "List" else dict) and action != "Delete":
            st.json(result)
        else:
            raise ApiError("Unexpected API response format.")
    except ApiError as error:
        _show_error(error)


def _show_admin_page() -> None:
    """Render the admin CRUD controls and list pagination."""
    st.header("Administration")
    resource = st.selectbox("Resource", ("predictions", "feedback"))
    action = st.selectbox("Action", ("List", "View", "Create", "Update", "Delete"))
    if resource is None or action is None:
        st.warning("Select a resource and an action.")
        return
    params = None
    if action == "List":
        page = st.number_input("Page", min_value=1, step=1)
        limit = st.number_input("Rows per page", min_value=1, max_value=500, value=100, step=1)
        params = {"limit": limit, "offset": (page - 1) * limit}
    protected = not (resource == "feedback" and action == "Create")
    if not protected:
        st.caption("Creating feedback uses the public endpoint and does not require a key.")
    _admin_request(resource, action, params, protected=protected)


def main() -> None:
    """Run the message analysis and administration UI."""
    st.set_page_config(page_title="Datatouille API")
    st.title("Datatouille API")
    page = st.sidebar.radio("Page", ("Analyze message", "Administration"))
    if page == "Administration":
        _show_admin_page()
    else:
        _show_message_page()


if __name__ == "__main__":
    main()
