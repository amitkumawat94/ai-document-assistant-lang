
import json

from app.graphs.rag_graph import rag_graph


async def stream_answer(question: str, chat_history: list | None = None,):

    initial_state = {
        "question": question,
        "chat_history": chat_history or [],
        "rewritten_question": "",
        "documents": [],
        "context": "",
        "answer": "",
    }

    # Stream custom events produced by LangGraph
    async for event in rag_graph.astream(
        initial_state,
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
