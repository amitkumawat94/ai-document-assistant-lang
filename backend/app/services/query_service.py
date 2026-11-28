from langchain_classic.retrievers.multi_query import MultiQueryRetriever


def create_multi_query_retriever(base_retriever, llm):
    return MultiQueryRetriever.from_llm(
        retriever=base_retriever,
        llm=llm,
    )