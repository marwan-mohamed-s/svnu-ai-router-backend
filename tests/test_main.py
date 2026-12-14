import json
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


def test_chat_routes_to_student_activities_with_query_field() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        if url == CLASSIFIER_API_URL:
            return httpx.Response(200, json={"task": "student_activities", "confidence": 1.0})
        if url == TEAM_ENDPOINTS["student_activities"]["url"]:
            body = json.loads(request.content.decode("utf-8"))
            assert body == {"query": "الأنشطة الطلابية"}
            return httpx.Response(
                200,
                json={
                    "results": [
                        {"Title": "يوم ترفيهي", "Date": "2026-11-19", "text": "تفاصيل النشاط."}
                    ]
                },
            )
        raise AssertionError(f"Unexpected URL: {url}")

    _override_http_client(handler)
    try:
        response = client.post("/chat", json={"question": "الأنشطة الطلابية"})
        assert response.status_code == 200
        assert response.json() == {
            "status": "success",
            "task": "student_activities",
            "confidence": 1.0,
            "answer": "يوم ترفيهي (2026-11-19)\nتفاصيل النشاط.",
        }
    finally:
        app.dependency_overrides.clear()


def test_chat_routes_to_courses_context_and_clarify() -> None:
    def handler_context(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        if url == CLASSIFIER_API_URL:
            return httpx.Response(200, json={"task": "courses", "confidence": 1.0})
        if url == TEAM_ENDPOINTS["courses"]["url"]:
            return httpx.Response(200, json={"context": "مادة التشريح - سنة أولى طب", "clarify": None})
        raise AssertionError(f"Unexpected URL: {url}")

    _override_http_client(handler_context)
    try:
        resp = client.post("/chat", json={"question": "مواد أولى طب"})
        assert resp.status_code == 200
        assert resp.json()["answer"] == "مادة التشريح - سنة أولى طب"
    finally:
        app.dependency_overrides.clear()

    def handler_clarify(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        if url == CLASSIFIER_API_URL:
            return httpx.Response(200, json={"task": "courses", "confidence": 1.0})
        if url == TEAM_ENDPOINTS["courses"]["url"]:
            return httpx.Response(200, json={"context": "", "clarify": "سنة كام؟"})
        raise AssertionError(f"Unexpected URL: {url}")

    _override_http_client(handler_clarify)
    try:
        resp = client.post("/chat", json={"question": "مواد كلية الطب"})
        assert resp.status_code == 200
        assert resp.json()["answer"] == "سنة كام؟"
    finally:
        app.dependency_overrides.clear()


def test_chat_routes_to_svnu_admin_news_government_and_achievements() -> None:
    cases = [
        ("svnu_admin", {"answer": "رئيس الجامعة الأهلية د. عباس منصور"}, "رئيس الجامعة الأهلية د. عباس منصور"),
        ("news", {"answer": "انعقاد مجلس جامعة قنا"}, "انعقاد مجلس جامعة قنا"),
        ("government", {"answer": "رئيس جامعة قنا — أحمد عكاوي."}, "رئيس جامعة قنا — أحمد عكاوي."),
        (
            "achievements",
            {
                "answer": "أحدث الإنجازات:",
                "results": [{"title": "فوز كروي", "date": "2026-12-08", "description": "المركز الأول"}],
            },
            "أحدث الإنجازات:\n\nفوز كروي (2026-12-08)\nالمركز الأول",
        ),
    ]
    for task_name, upstream_payload, expected_answer in cases:
        def handler(request: httpx.Request, t: str = task_name, p: dict = upstream_payload) -> httpx.Response:
            url = str(request.url)
            if url == CLASSIFIER_API_URL:
                return httpx.Response(200, json={"task": t, "confidence": 1.0})
            if url == TEAM_ENDPOINTS[t]["url"]:
                return httpx.Response(200, json=p)
            raise AssertionError(f"Unexpected URL: {url}")

        _override_http_client(handler)
        try:
            resp = client.post("/chat", json={"question": "سؤال تجريبي"})
            assert resp.status_code == 200
            assert resp.json() == {
                "status": "success",
                "task": task_name,
                "confidence": 1.0,
                "answer": expected_answer,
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
        return httpx.Response(200, json={"task": "svu_activities", "confidence": 0.88})

    _override_http_client(handler)
    try:
        response = client.post("/chat", json={"question": "أنشطة جامعة جنوب الوادي الحكومية"})
        assert response.status_code == 200
        body = response.json()
        assert body["status"] == "unavailable"
        assert body["task"] == "svu_activities"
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
