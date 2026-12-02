from fastapi import APIRouter
from fastapi.responses import StreamingResponse

from app.schemas.document_schema import ChatRequest
from app.services.rag_service import stream_answer_agentic

router = APIRouter(prefix="/chat", tags=["Chat"])

@router.post("")
async def chat_stream(request: ChatRequest):
    return StreamingResponse(
        stream_answer_agentic(request.question, thread_id=request.thread_id),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
        },
    )