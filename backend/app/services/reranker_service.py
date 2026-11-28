from langchain_classic.retrievers import ContextualCompressionRetriever
from langchain_classic.retrievers.document_compressors import (
    CrossEncoderReranker,
)
from langchain_community.cross_encoders import HuggingFaceCrossEncoder

from app.services.vector_service import create_retriever


def create_reranked_retriever(
    k: int = 5,
    fetch_k: int = 20,
    document_id: str | None = None,
):
    # 1. Retrieve a larger set of candidates
    base_retriever = create_retriever(
        k=fetch_k,
        search_type="similarity",
        document_id=document_id,
    )

    # 2. Load the cross-encoder model
    cross_encoder = HuggingFaceCrossEncoder(
        model_name="BAAI/bge-reranker-base",
    )

    # 3. Create the reranker
    compressor = CrossEncoderReranker(
        model=cross_encoder,
        top_n=k,
    )

    # 4. Combine retrieval + reranking
    reranked_retriever = ContextualCompressionRetriever(
        base_retriever=base_retriever,
        base_compressor=compressor,
    )

    return reranked_retriever