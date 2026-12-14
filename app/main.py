from collections.abc import AsyncIterator
from typing import Annotated, Any

import httpx
from fastapi import Depends, FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

app = FastAPI(title="Python Backend API", version="0.1.0")

# السماح للفرونت إند بالاتصال بالسيرفر
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# رابط موديل التصنيف
CLASSIFIER_API_URL = "https://radwaelshater-routing.hf.space/classify"

# قاموس يربط اسم كل تصنيف (task) بلينك التيم المسؤول وشكل الطلب والرد
TEAM_ENDPOINTS: dict[str, dict[str, str]] = {
    "admission": {
        "url": "https://uni-guide-streamlit-version-ejsl.vercel.app/retrieve",
        "request_field": "question",
        "response_type": "chunks",
    },
    "unistaff": {
        "url": "https://svnu-api.vercel.app/ask",
        "request_field": "question",
        "response_type": "answer",
    },
    "svnu_admin": {
        "url": "https://rag-project-semantic-web.vercel.app/ask",
        "request_field": "question",
        "response_type": "answer",
    },
    "student_activities": {
        "url": "https://svnu-semantic-search-api-production.up.railway.app/search",
        "request_field": "query",
        "response_type": "results",
    },
    "courses": {
        "url": "https://svnu-courses-api.vercel.app/ask",
        "request_field": "question",
        "response_type": "courses",
    },
    "news": {
        "url": "https://news-svnu-svu-gtbk.vercel.app/ask",
        "request_field": "question",
        "response_type": "answer",
    },
    "government": {
        "url": "https://qena-gov-api.vercel.app/ask",
        "request_field": "question",
        "response_type": "answer",
    },
    "achievements": {
        "url": "https://qena-achivements-rag.vercel.app/ask",
        "request_field": "question",
        "response_type": "answer_with_results",
    },
}


class ChatRequest(BaseModel):
    """Schema for incoming chat questions from the frontend."""

    question: str


class ChatResponse(BaseModel):
    """Unified response returned to the frontend."""

    status: str
    task: str | None = None
    confidence: float | None = None
    answer: str


async def get_http_client() -> AsyncIterator[httpx.AsyncClient]:
    """Provide an async HTTP client (can be overridden in tests)."""
    async with httpx.AsyncClient(timeout=30.0) as client:
        yield client


def _format_result_item(item: dict[str, Any]) -> str:
    """Format a single item from a search results list into readable text."""
    title = (item.get("Title") or item.get("title") or "").strip()
    date = (item.get("date") or item.get("Date") or "").strip()
    body = (item.get("text") or item.get("description") or item.get("summary") or "").strip()

    header = f"{title} ({date})" if title and date else title
    if header and body:
        return f"{header}\n{body}"
    return header or body


def extract_answer(data: dict[str, Any], response_type: str) -> str:
    """Normalize different team API responses into a single answer string."""
    if response_type == "chunks":
        chunks = data.get("chunks") or []
        texts = [c["text"].strip() for c in chunks[:3] if isinstance(c, dict) and c.get("text")]
        return "\n\n---\n\n".join(texts) if texts else "لم يتم العثور على إجابة مطابقة"

    if response_type == "results":
        results = data.get("results") or []
        items = [_format_result_item(r) for r in results[:3] if isinstance(r, dict)]
        items = [text for text in items if text]
        return "\n\n---\n\n".join(items) if items else "لم يتم العثور على نتائج مطابقة"

    if response_type == "courses":
        context = (data.get("context") or "").strip()
        if context:
            return context
        clarify = (data.get("clarify") or "").strip()
        return clarify if clarify else "لم يتم العثور على مقررات مطابقة"

    if response_type == "answer_with_results":
        intro = (data.get("answer") or "").strip()
        results = data.get("results") or []
        items = [_format_result_item(r) for r in results[:5] if isinstance(r, dict)]
        items = [text for text in items if text]
        if intro and items:
            return intro + "\n\n" + "\n\n---\n\n".join(items)
        if items:
            return "\n\n---\n\n".join(items)
        return intro or "مفيش إجابة راجعة"

    return str(data.get("answer") or "مفيش إجابة راجعة")


async def classify_question(
    client: httpx.AsyncClient,
    question: str,
) -> tuple[str | None, float | None]:
    """Send the question to the classifier API and return (task, confidence)."""
    response = await client.post(CLASSIFIER_API_URL, json={"question": question})
    response.raise_for_status()
    data = response.json()
    return data.get("task"), data.get("confidence")


async def ask_team_endpoint(
    client: httpx.AsyncClient,
    endpoint_cfg: dict[str, str],
    question: str,
) -> str:
    """Forward the question to the selected team endpoint and extract the answer."""
    request_field = endpoint_cfg.get("request_field", "question")
    response = await client.post(endpoint_cfg["url"], json={request_field: question})
    response.raise_for_status()
    data = response.json()
    return extract_answer(data, endpoint_cfg["response_type"])


@app.get("/")
def read_root() -> dict[str, str]:
    """Return a welcome message and docs URL."""
    return {"message": "FastAPI backend is ready", "docs": "/docs"}


@app.get("/health")
def health_check() -> dict[str, str]:
    """Simple health check endpoint."""
    return {"status": "ok"}


@app.post("/chat", response_model=ChatResponse)
async def chat_endpoint(
    req: ChatRequest,
    client: Annotated[httpx.AsyncClient, Depends(get_http_client)],
) -> ChatResponse:
    """Classify the question, route it to the matching AI endpoint, and return the answer."""
    try:
        task, confidence = await classify_question(client, req.question)

        if not task:
            return ChatResponse(
                status="unclassified",
                task=None,
                confidence=confidence,
                answer="موديل التصنيف لم يحدد تخصصاً مناسباً لهذا السؤال.",
            )

        endpoint_cfg = TEAM_ENDPOINTS.get(task)
        if endpoint_cfg is None:
            return ChatResponse(
                status="unavailable",
                task=task,
                confidence=confidence,
                answer=f"التصنيف ({task}) غير مربوط بلينك تيم حالياً.",
            )

        answer = await ask_team_endpoint(client, endpoint_cfg, req.question)
        return ChatResponse(
            status="success",
            task=task,
            confidence=confidence,
            answer=answer,
        )

    except httpx.TimeoutException as exc:
        raise HTTPException(status_code=504, detail="السيرفر اتأخر في الرد") from exc
    except httpx.HTTPStatusError as exc:
        raise HTTPException(
            status_code=502,
            detail=f"السيرفر الخارجي رجع خطأ: {exc.response.status_code}",
        ) from exc
    except httpx.RequestError as exc:
        raise HTTPException(
            status_code=502,
            detail=f"خطأ في الاتصال بالسيرفر الخارجي: {exc}",
        ) from exc
