from fastapi import APIRouter
from fastapi.responses import StreamingResponse

from app.schemas.document_schema import ChatRequest
from app.services.rag_service import stream_answer

router = APIRouter(prefix="/chat", tags=["Chat"])

@router.post("")
async def chat_stream(request: ChatRequest):
    return StreamingResponse(
        stream_answer(request.question, request.chat_history),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
        },
    )