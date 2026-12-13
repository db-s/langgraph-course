from typing import Any, Dict

from graph.state import GraphState
from ingestion import retriever


def retrieve(state: GraphState) -> Dict[str, Any]:
    print("----- RETRIEVE -----")
    question = state["question"]
    retrieved_docs = retriever.invoke(question)
    formatted_docs = [doc.page_content for doc in retrieved_docs]

    print(formatted_docs)

    return {"question": question, "documents": formatted_docs}
