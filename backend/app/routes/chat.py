from fastapi import APIRouter
from fastapi.responses import StreamingResponse

from app.schemas.document_schema import ChatRequest
from app.services.rag_service import answer_question, stream_answer

router = APIRouter(prefix="/chat", tags=["Chat"])

@router.post("/chat-without-stream")
async def chat(request: ChatRequest):

    result = await answer_question(
            request.question
        )

    return result

@router.post("")
async def chat_stream(request: ChatRequest):
    return StreamingResponse(
        stream_answer(request.question),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
        },
    )