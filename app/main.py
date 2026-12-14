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

# قاموس يربط اسم كل تصنيف (task) بلينك التيم المسؤول وشكل الرد بتاعه
TEAM_ENDPOINTS: dict[str, dict[str, str]] = {
    "admission": {
        "url": "https://uni-guide-streamlit-version-ejsl.vercel.app/retrieve",
        "response_type": "chunks",
    },
    "svnu_admin": {
        "url": "https://svnu-api.vercel.app/ask",
        "response_type": "answer",
    },
    "unistaff": {
        "url": "https://svnu-api.vercel.app/ask",
        "response_type": "answer",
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


def extract_answer(data: dict[str, Any], response_type: str) -> str:
    """Normalize different team API responses into a single answer string."""
    if response_type == "chunks":
        chunks = data.get("chunks") or []
        texts = [c["text"].strip() for c in chunks[:3] if isinstance(c, dict) and c.get("text")]
        return "\n\n---\n\n".join(texts) if texts else "لم يتم العثور على إجابة مطابقة"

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
    response = await client.post(endpoint_cfg["url"], json={"question": question})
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
