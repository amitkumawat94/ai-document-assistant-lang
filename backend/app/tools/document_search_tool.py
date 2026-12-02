from langchain.tools import tool
from langgraph.config import get_stream_writer

from app.services.vector_service import create_retriever
from app.services.rag_components import format_documents


@tool
async def search_documents(query: str) -> str:
    """
    Search the uploaded documents for information relevant to the user's question.

    Use this tool when the answer requires information from the uploaded documents.
    """
    try:
        retriever = create_retriever(
            k=5,
            search_type="mmr",
            document_id=None,
        )

        documents = await retriever.ainvoke(query)
        
        writer = get_stream_writer()

        sources = [
            {
                "source": document.metadata.get("source"),
                "page": document.metadata.get("page"),
                "page_label": document.metadata.get("page_label"),
                "content": document.page_content,
            }
            for document in documents
        ]

        writer({
            "event": "sources",
            "data": sources,
        })

        if not documents:
            return "No relevant documents were found."

        return format_documents(documents)
    except Exception:
        return (
            "Document search failed. "
            "No document information was retrieved. "
            "Do not assume or invent information from the documents."
        )