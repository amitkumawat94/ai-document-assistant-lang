from langchain_groq import ChatGroq
from app.config import settings
from app.tools.document_search_tool import search_documents


model = ChatGroq(
    model=settings.groq_model,
    api_key=settings.groq_api_key,
    temperature=0,
)

tools = [search_documents]

model_with_tools = model.bind_tools(tools)