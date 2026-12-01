from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser


query_rewrite_prompt = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            """Rewrite the user's latest question into a standalone question.

Use the conversation history to resolve references such as:
- it
- they
- them
- this
- that
- the above
- previous question

Do not answer the question.

Return only the rewritten question.""",
        ),
        (
            "human",
            """Conversation history:
{chat_history}

Latest question:
{question}

Standalone question:""",
        ),
    ]
)


def create_query_rewriter(model):
    return query_rewrite_prompt | model | StrOutputParser()

def format_chat_history(chat_history):
    formatted_messages = []

    for message in chat_history:

        if isinstance(message, dict):
            role = message["role"]
            content = message["content"]
        else:
            role = message.type if hasattr(message, "type") else message.role
            content = message.content

        formatted_messages.append(
            f"{role}: {content}"
        )

    return "\n".join(formatted_messages)