from langgraph.graph import MessagesState
from langgraph.graph import StateGraph, START, END
from langgraph.config import get_stream_writer
from langgraph.checkpoint.memory import MemorySaver
from langchain_core.messages import HumanMessage, AIMessage

from app.config import settings
from app.services.vector_service import create_retriever
from app.services.rag_components import (
    format_documents,
    answer_chain,
)
from app.services.query_rewrite_service import (
    create_query_rewriter,
    format_chat_history,
)
from langchain_groq import ChatGroq


# 1. Initialize the model used for query rewriting
model = ChatGroq(
    model=settings.groq_model,
    api_key=settings.groq_api_key,
    temperature=0,
)

query_rewriter = create_query_rewriter(model)


# 2. Define graph state
class RAGState(MessagesState):
    question: str
    rewritten_question: str
    documents: list
    context: str
    answer: str


# 3. Rewrite the user's question
async def rewrite_question(state: RAGState):

    question = state["question"]
    messages = state["messages"]

    # Use previous conversation messages,
    # excluding the current question.
    previous_messages = messages[:-1]

    if not previous_messages:
        rewritten_question = question
    else:
        chat_history = format_chat_history([
            {
                "role": (
                    "user" if isinstance(message, HumanMessage)
                    else "assistant"
                ),
                "content": message.content,
            }
            for message in previous_messages
        ])

        rewritten_question = await query_rewriter.ainvoke({
            "chat_history": chat_history,
            "question": question,
        })

    return {
        "rewritten_question": rewritten_question
    }


# 4. Retrieve documents using the rewritten question
async def retrieve_documents(state: RAGState):

    retriever = create_retriever(
        k=5,
        search_type="mmr",
        document_id=None,
    )

    documents = await retriever.ainvoke(
        state["rewritten_question"]
    )

    context = format_documents(documents)

    # Send sources to the frontend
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

    return {
        "documents": documents,
        "context": context,
    }


# 5. Decide what happens after retrieval
def route_after_retrieval(state: RAGState):

    if state["documents"]:
        return "has_documents"

    return "no_documents"


# 6. Generate and stream the answer
async def generate_answer(state: RAGState):

    writer = get_stream_writer()

    full_answer = ""

    async for chunk in answer_chain.astream({
        "context": state["context"],
        "question": state["rewritten_question"],
    }):

        if chunk:
            full_answer += chunk

            writer({
                "event": "token",
                "data": chunk,
            })

    return {
        "answer": full_answer,
        "messages": [
            AIMessage(content=full_answer)
        ],
    }


# 7. Handle no retrieved documents
def handle_no_documents(state: RAGState):

    message = (
        "I couldn't find relevant information "
        "in the uploaded documents."
    )

    writer = get_stream_writer()

    writer({
        "event": "token",
        "data": message,
    })

    return {
        "answer": message
    }


# 8. Build the graph
builder = StateGraph(RAGState)

builder.add_node(
    "rewrite_question",
    rewrite_question,
)

builder.add_node(
    "retrieve_documents",
    retrieve_documents,
)

builder.add_node(
    "generate_answer",
    generate_answer,
)

builder.add_node(
    "handle_no_documents",
    handle_no_documents,
)


# 9. Connect the graph
builder.add_edge(
    START,
    "rewrite_question",
)

builder.add_edge(
    "rewrite_question",
    "retrieve_documents",
)

builder.add_conditional_edges(
    "retrieve_documents",
    route_after_retrieval,
    {
        "has_documents": "generate_answer",
        "no_documents": "handle_no_documents",
    },
)

builder.add_edge(
    "generate_answer",
    END,
)

builder.add_edge(
    "handle_no_documents",
    END,
)

# In-memory checkpoint storage
memory = MemorySaver()


# 10. Compile with checkpointing enabled
rag_graph = builder.compile(checkpointer=memory)