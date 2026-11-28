from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
import uuid

def load_pdf(file_path: str):

    loader = PyPDFLoader(file_path)

    documents = loader.load()

    return documents


def split_documents(documents):

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200,
    )

    chunks = splitter.split_documents(documents)

    return chunks

def process_pdf(file_path: str, source_name: str):

    documents = load_pdf(file_path)

    for document in documents:
        document.metadata["source"] = source_name
        document.metadata["document_id"] = str(uuid.uuid4())

    chunks = split_documents(documents)

    return documents, chunks