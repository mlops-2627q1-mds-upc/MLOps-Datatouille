"""
Prometheus metrics of the API.

Prometheus scrapes them from ``GET /metrics``. Besides the metrics defined here, the default
registry exposes the process metrics of the client library (CPU time, resident memory, open
file descriptors), which Grafana uses for the resource panels.

Request metrics are labelled with the route template (``/feedback``), never with the raw URL,
so the number of time series stays bounded whatever clients send.
"""

from collections.abc import Awaitable, Callable
import time

from fastapi import Request, Response
from prometheus_client import CONTENT_TYPE_LATEST, Counter, Histogram, generate_latest

METRICS_PATH = "/metrics"
UNMATCHED_ROUTE = "unmatched"

REQUEST_COUNT = Counter(
    "http_requests_total",
    "HTTP requests handled by the API.",
    ["method", "path", "status"],
)
REQUEST_LATENCY = Histogram(
    "http_request_duration_seconds",
    "Time taken by the API to answer a request.",
    ["method", "path"],
)
PREDICTION_COUNT = Counter(
    "spam_predictions_total",
    "Messages classified by the API, by predicted label.",
    ["label"],
)


def route_label(request: Request) -> str:
    """
    Return the route template matched by a request.

    Args:
        request: Request already routed (the router stores the match in the ASGI scope).

    Returns:
        Route template such as ``/feedback``, or ``unmatched`` for unknown URLs.
    """
    route = request.scope.get("route")
    path = getattr(route, "path", None)
    return path if isinstance(path, str) else UNMATCHED_ROUTE


async def metrics_middleware(
    request: Request, call_next: Callable[[Request], Awaitable[Response]]
) -> Response:
    """
    Count the request and measure its duration.

    Args:
        request: Incoming request.
        call_next: Next handler of the middleware chain.

    Returns:
        The response of the endpoint, unchanged.

    Raises:
        Exception: Any error raised by the endpoint is recorded as a 500 and re-raised.
    """
    if request.url.path == METRICS_PATH:
        return await call_next(request)

    start = time.perf_counter()
    status_code = 500
    try:
        response = await call_next(request)
        status_code = response.status_code
        return response
    finally:
        path = route_label(request)
        REQUEST_COUNT.labels(request.method, path, str(status_code)).inc()
        REQUEST_LATENCY.labels(request.method, path).observe(time.perf_counter() - start)


def render_metrics() -> Response:
    """
    Serialize the metrics registry in the Prometheus text format.

    Returns:
        Response with the metrics and the content type that Prometheus expects.
    """
    return Response(content=generate_latest(), media_type=CONTENT_TYPE_LATEST)
