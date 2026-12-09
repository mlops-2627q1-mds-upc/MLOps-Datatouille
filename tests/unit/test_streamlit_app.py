"""Exercise the Streamlit workflows without a model, database, or network."""

from collections.abc import Callable, Iterator
import json

import httpx
import pytest
from streamlit.testing.v1 import AppTest

from src.config import PROJ_ROOT

API_URL = "https://api.example.test"
TEST_KEY = "test-admin-key"
MESSAGE = "Can we meet on Monday?"
MESSAGE_BUTTONS = ["Spam example", "Not spam example", "Predict", "Summarize"]
MockApi = Callable[[Callable[[httpx.Request], httpx.Response]], list[httpx.Request]]


@pytest.fixture
def ui(monkeypatch: pytest.MonkeyPatch) -> AppTest:
    """Start the UI with an API URL distinct from the local default."""
    monkeypatch.setattr("src.api.settings.API_BASE_URL", API_URL)
    return AppTest.from_file(str(PROJ_ROOT / "src" / "api" / "streamlit_app.py")).run()


@pytest.fixture
def mock_api(
    monkeypatch: pytest.MonkeyPatch,
) -> Iterator[MockApi]:
    """Capture HTTP requests and provide responses through HTTPX's mock transport."""
    clients: list[httpx.Client] = []

    def configure(
        respond: Callable[[httpx.Request], httpx.Response],
    ) -> list[httpx.Request]:
        requests: list[httpx.Request] = []

        def capture(request: httpx.Request) -> httpx.Response:
            requests.append(request)
            return respond(request)

        client = httpx.Client(transport=httpx.MockTransport(capture))
        clients.append(client)
        monkeypatch.setattr(httpx, "request", client.request)
        return requests

    yield configure
    for client in clients:
        client.close()


@pytest.mark.parametrize(("label", "opposite"), [("spam", "not_spam"), ("not_spam", "spam")])
@pytest.mark.parametrize("answer", ["Yes", "No"])
def test_prediction_then_feedback(
    ui: AppTest,
    mock_api: MockApi,
    label: str,
    opposite: str,
    answer: str,
) -> None:
    """Display the matching status box and send the confirmed or opposite label."""
    corrected_label = label if answer == "Yes" else opposite

    def respond(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/predict":
            return httpx.Response(
                200,
                json={
                    "model_name": "spam-classifier",
                    "model_version": "7",
                    "threshold": 0.5,
                    "predictions": [
                        {
                            "prediction_id": 23,
                            "label": label,
                            "confidence": 0.95,
                            "spam_probability": 0.95 if label == "spam" else 0.05,
                        }
                    ],
                },
            )
        return httpx.Response(
            201,
            json={
                "id": 1,
                "prediction_id": 23,
                "created_at": "2026-01-01T00:00:00Z",
                "predicted_label": label,
                "corrected_label": corrected_label,
                "model_version": "7",
                "message": "Feedback stored",
            },
        )

    requests = mock_api(respond)
    assert [button.label for button in ui.button] == MESSAGE_BUTTONS
    assert ui.text_area[0].value == ""
    ui.text_area[0].set_value(MESSAGE)
    ui.button(key="predict_message").click().run()
    assert not ui.exception
    assert [box.value for box in ui.error] == (["Spam"] if label == "spam" else [])
    assert [box.value for box in ui.success] == (["Not spam"] if label == "not_spam" else [])
    assert [text.value for text in ui.text] == ["Confidence: 95.0%"]
    assert any(item.value == "Is it correct?" for item in ui.markdown)
    assert [button.label for button in ui.button] == [*MESSAGE_BUTTONS, "Yes", "No"]
    ui.button(key=f"feedback_{answer.lower()}").click().run()
    assert not ui.exception
    assert ui.success[-1].value == "Feedback submitted."
    assert [button.label for button in ui.button] == MESSAGE_BUTTONS
    assert [
        (request.method, str(request.url), json.loads(request.content)) for request in requests
    ] == [
        ("POST", f"{API_URL}/predict", {"texts": [MESSAGE]}),
        ("POST", f"{API_URL}/feedback", {"prediction_id": 23, "corrected_label": corrected_label}),
    ]
    assert all("X-API-Key" not in request.headers for request in requests)
    ui.text_area[0].set_value("A new message").run()
    assert not (ui.success or ui.error)
    assert not ui.text


@pytest.mark.parametrize("status", [200, 422, 502])
def test_summarize_shows_result_or_api_error_without_feedback(
    ui: AppTest,
    mock_api: MockApi,
    status: int,
) -> None:
    """Use only the summary endpoint and display validation or service failures."""
    responses = {
        200: {"summary": "Meeting on Monday."},
        422: {"detail": [{"msg": "Invalid message", "input": "do not echo this"}]},
        502: {"detail": "No summarization service returned a summary"},
    }
    requests = mock_api(lambda _: httpx.Response(status, json=responses[status]))
    ui.text_area[0].set_value(MESSAGE)
    ui.button(key="summarize_message").click().run()
    assert not ui.exception
    assert [button.label for button in ui.button] == MESSAGE_BUTTONS
    assert len(requests) == 1
    assert requests[0].method == "POST"
    assert str(requests[0].url) == f"{API_URL}/summarize"
    assert json.loads(requests[0].content) == {"text": MESSAGE}
    if status == 200:
        assert ui.text[0].value == "Meeting on Monday."
    else:
        assert ui.error
        assert f"HTTP {status}" in ui.text[0].value
        assert "do not echo this" not in ui.text[0].value


def test_example_buttons_replace_message_without_sending_a_request(
    ui: AppTest, mock_api: MockApi
) -> None:
    """Fill editable examples and clear the previous result without auto-submitting."""
    requests = mock_api(lambda _: httpx.Response(200, json={"summary": "Earlier result"}))
    ui.text_area[0].set_value(MESSAGE)
    ui.button(key="summarize_message").click().run()
    assert ui.text[0].value == "Earlier result"

    ui.button[0].click().run()
    assert not ui.exception
    assert "FREE prize" in ui.text_area[0].value
    assert not ui.text

    ui.button[1].click().run()
    assert not ui.exception
    assert "project meeting" in ui.text_area[0].value
    assert len(requests) == 1


@pytest.mark.parametrize("resource", ["predictions", "feedback"])
@pytest.mark.parametrize(
    ("action", "method", "status"),
    [
        ("List", "GET", 200),
        ("View", "GET", 200),
        ("Create", "POST", 201),
        ("Update", "PUT", 200),
        ("Delete", "DELETE", 204),
    ],
)
def test_admin_routes(
    ui: AppTest,
    mock_api: MockApi,
    resource: str,
    action: str,
    method: str,
    status: int,
) -> None:
    """Send the expected CRUD request, pagination, and per-operation authentication."""
    record = {"id": 9}
    response = (
        httpx.Response(status)
        if status == 204
        else httpx.Response(status, json=[record] if action == "List" else record)
    )
    requests = mock_api(lambda _: response)
    ui.sidebar.radio[0].set_value("Administration").run()
    ui.selectbox[0].set_value(resource)
    ui.selectbox[1].set_value(action).run()

    public_create = resource == "feedback" and action == "Create"
    if not public_create:
        ui.text_input[0].set_value(TEST_KEY)
    if action == "List":
        ui.number_input[0].set_value(3)
        ui.number_input[1].set_value(25)
    if action in ("View", "Update", "Delete") or public_create:
        ui.number_input[0].set_value(9)
    payload: dict[str, object] | None = None
    if action in ("Create", "Update"):
        if resource == "predictions":
            ui.text_area[0].set_value(MESSAGE)
            ui.text_input[1].set_value("spam-classifier")
            ui.text_input[2].set_value("7")
            ui.number_input[-2].set_value(0.95)
            payload = {
                "text": MESSAGE,
                "predicted_label": "spam",
                "spam_probability": 0.95,
                "threshold": 0.5,
                "model_name": "spam-classifier",
                "model_version": "7",
            }
        else:
            ui.main.radio[0].set_value("not_spam")
            payload = {"corrected_label": "not_spam"}
            if public_create:
                payload["prediction_id"] = 9
    if action == "Delete":
        ui.button[0].click().run()
        assert ui.warning and not requests
        ui.text_input[0].set_value(TEST_KEY)
        ui.number_input[0].set_value(9)
        ui.checkbox[0].check()

    ui.button[0].click().run()
    assert not ui.exception
    assert not ui.error
    assert "admin_request_key" not in ui.session_state
    assert len(requests) == 1
    request = requests[0]
    assert request.method == method
    assert request.url.host == "api.example.test"
    suffix = "/9" if action in ("View", "Update", "Delete") else ""
    assert request.url.path == f"/{resource}{suffix}"
    assert dict(request.url.params) == (
        {"limit": "25", "offset": "50"} if action == "List" else {}
    )
    assert request.headers.get("X-API-Key") == (None if public_create else TEST_KEY)
    assert (json.loads(request.content) if request.content else None) == payload
    if action == "Delete":
        assert ui.success[0].value == "Record deleted."
    else:
        assert json.loads(ui.json[0].value) == ([record] if action == "List" else record)
