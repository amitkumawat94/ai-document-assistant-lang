from pydantic import BaseModel, Field


class DocumentSearchRequest(BaseModel):

    question: str = Field(
        min_length=1,
        description="Question to search for in uploaded documents",
    )

    k: int = Field(
        default=5,
        ge=1,
        le=20,
        description="Number of relevant chunks to retrieve",
    )
    
class ChatMessage(BaseModel):
    role: str
    content: str

class ChatRequest(BaseModel):

    question: str = Field(
        min_length=1,
        description="Question about uploaded documents",
    )
    document_id: str | None = Field(
        default=None,
        description="Optional document ID to restrict retrieval",
    )
    chat_history: list[ChatMessage] = Field(
        default_factory=list,
        description="Previous conversation messages",
    )