from langchain_qdrant import QdrantVectorStore
from qdrant_client.models import (
    Filter,
    FieldCondition,
    MatchValue,
)
from app.services.embedding_service import get_embeddings


COLLECTION_NAME = "langchain_documents"

QDRANT_URL = "http://localhost:6333"


def create_vector_store(chunks):

    embeddings = get_embeddings()

    vector_store = QdrantVectorStore.from_documents(
        documents=chunks,
        embedding=embeddings,
        url=QDRANT_URL,
        collection_name=COLLECTION_NAME,
    )

    return vector_store

def get_vector_store():

    embeddings = get_embeddings()

    vector_store = QdrantVectorStore.from_existing_collection(
        embedding=embeddings,
        url=QDRANT_URL,
        collection_name=COLLECTION_NAME,
    )

    return vector_store

def create_retriever(k: int = 5, search_type: str = "similarity", document_id: str | None = None):

    vector_store = get_vector_store()
    search_kwargs = {
        "k": k,
    }
    if search_type == "mmr":
        search_kwargs["fetch_k"] = 20

    if document_id:
        search_kwargs["filter"] = Filter(
            must=[
                FieldCondition(
                    key="metadata.document_id",
                    match=MatchValue(value=document_id),
                )
            ]
        )
        
    retriever = vector_store.as_retriever(
        search_type=search_type,
        search_kwargs=search_kwargs
    )

    return retriever