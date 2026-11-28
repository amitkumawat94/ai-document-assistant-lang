import os
import tempfile

from fastapi import APIRouter, UploadFile, File, HTTPException

from app.services.document_service import process_pdf
from app.services.vector_service import create_vector_store

router = APIRouter(
    prefix="/documents",
    tags=["Documents"],
)


@router.post("/upload")
async def upload_document(
    file: UploadFile = File(...)
):

    if not file.filename.lower().endswith(".pdf"):
        raise HTTPException(
            status_code=400,
            detail="Only PDF files are supported",
        )
    
    suffix = os.path.splitext(file.filename)[1]

    with tempfile.NamedTemporaryFile(
        delete=False,
        suffix=suffix,
    ) as temp_file:

        content = await file.read()

        temp_file.write(content)

        temp_file_path = temp_file.name

    try:
        # 1. Load PDF and create chunks
        documents, chunks = process_pdf(temp_file_path, file.filename)

         # 2. Generate embeddings and store in Qdrant
        vector_store = create_vector_store(chunks)
        return {
            "filename": file.filename,
            "pages": len(documents),
            "chunks": len(chunks),
            "collection": "langchain_documents",
            "message": "Document uploaded and indexed successfully",
        }
        

    finally:

        os.remove(temp_file_path)