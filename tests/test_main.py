from collections.abc import AsyncIterator, Callable

import httpx
from fastapi.testclient import TestClient

from app.main import CLASSIFIER_API_URL, TEAM_ENDPOINTS, app, get_http_client

client = TestClient(app)


def _override_http_client(handler: Callable[[httpx.Request], httpx.Response]) -> None:
    transport = httpx.MockTransport(handler)

    async def _mock_client() -> AsyncIterator[httpx.AsyncClient]:
        async with httpx.AsyncClient(transport=transport) as async_client:
            yield async_client

    app.dependency_overrides[get_http_client] = _mock_client


def test_health_check() -> None:
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_chat_routes_to_svnu_answer_endpoint() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        if url == CLASSIFIER_API_URL:
            return httpx.Response(200, json={"task": "unistaff", "confidence": 0.95})
        if url == TEAM_ENDPOINTS["unistaff"]["url"]:
            return httpx.Response(200, json={"answer": "جامعة جنوب الوادي الأهلية تضم عدة كليات."})
        raise AssertionError(f"Unexpected URL: {url}")

    _override_http_client(handler)
    try:
        response = client.post("/chat", json={"question": "ما هي كليات الجامعة؟"})
        assert response.status_code == 200
        assert response.json() == {
            "status": "success",
            "task": "unistaff",
            "confidence": 0.95,
            "answer": "جامعة جنوب الوادي الأهلية تضم عدة كليات.",
        }
    finally:
        app.dependency_overrides.clear()


def test_chat_routes_to_admission_chunks_endpoint() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        if url == CLASSIFIER_API_URL:
            return httpx.Response(200, json={"task": "admission", "confidence": 1.0})
        if url == TEAM_ENDPOINTS["admission"]["url"]:
            return httpx.Response(
                200,
                json={
                    "chunks": [
                        {"text": "الشرط الأول للتقديم."},
                        {"text": "الشرط الثاني للتقديم."},
                    ]
                },
            )
        raise AssertionError(f"Unexpected URL: {url}")

    _override_http_client(handler)
    try:
        response = client.post("/chat", json={"question": "ما هي شروط التقديم؟"})
        assert response.status_code == 200
        assert response.json() == {
            "status": "success",
            "task": "admission",
            "confidence": 1.0,
            "answer": "الشرط الأول للتقديم.\n\n---\n\nالشرط الثاني للتقديم.",
        }
    finally:
        app.dependency_overrides.clear()


def test_chat_handles_unclassified_task() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        assert str(request.url) == CLASSIFIER_API_URL
        return httpx.Response(200, json={"task": None, "confidence": 0.0})

    _override_http_client(handler)
    try:
        response = client.post("/chat", json={"question": "أين تقع الجامعة؟"})
        assert response.status_code == 200
        body = response.json()
        assert body["status"] == "unclassified"
        assert body["task"] is None
    finally:
        app.dependency_overrides.clear()


def test_chat_handles_unavailable_team_endpoint() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        assert str(request.url) == CLASSIFIER_API_URL
        return httpx.Response(200, json={"task": "news", "confidence": 0.88})

    _override_http_client(handler)
    try:
        response = client.post("/chat", json={"question": "آخر أخبار الجامعة؟"})
        assert response.status_code == 200
        body = response.json()
        assert body["status"] == "unavailable"
        assert body["task"] == "news"
    finally:
        app.dependency_overrides.clear()


def test_chat_timeout_returns_504() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("timed out", request=request)

    _override_http_client(handler)
    try:
        response = client.post("/chat", json={"question": "سؤال"})
        assert response.status_code == 504
    finally:
        app.dependency_overrides.clear()


def test_chat_upstream_error_returns_502() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(500, json={"error": "upstream down"})

    _override_http_client(handler)
    try:
        response = client.post("/chat", json={"question": "سؤال"})
        assert response.status_code == 502
    finally:
        app.dependency_overrides.clear()
