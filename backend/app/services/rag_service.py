
import json
from langchain_core.messages import HumanMessage
from langgraph.errors import GraphRecursionError

from app.graphs.rag_graph import rag_graph
from app.graphs.agentic_rag_graph import agentic_rag_graph


async def stream_answer(question: str, thread_id: str = "default"):

    initial_state = {
        "question": question,
        "messages": [
            HumanMessage(content=question)
        ],
    }

    config = {
        "configurable": {
            "thread_id": thread_id
        }
    }

    # Stream custom events produced by LangGraph
    async for event in rag_graph.astream(
        initial_state,
        config=config,
        stream_mode="custom",
    ):

        event_type = event["event"]
        event_data = event["data"]

        yield (
            f"event: {event_type}\n"
            f"data: {json.dumps(event_data, ensure_ascii=False)}\n\n"
        )

    # Signal completion after the graph finishes
    yield "event: done\ndata: {}\n\n"

#agentic rag
async def stream_answer_agentic( question: str, thread_id: str = "default"):

    initial_state = {
        "question": question,
        "messages": [
            HumanMessage(content=question)
        ],
        "rewritten_question": "",
    }

    config = {
        "configurable": {
            "thread_id": thread_id
        },
        "recursion_limit": 15
    }
    try:
        async for event in agentic_rag_graph.astream(
            initial_state,
            config=config,
            stream_mode="custom",
        ):

            event_type = event["event"]
            event_data = event["data"]

            yield (
                f"event: {event_type}\n"
                f"data: {json.dumps(event_data, ensure_ascii=False)}\n\n"
            )
    except GraphRecursionError:
        yield (
            "event: error\n"
            'data: {"message": "The agent reached its execution limit. Please try a simpler question."}\n\n'
        )
    yield "event: done\ndata: {}\n\n"
