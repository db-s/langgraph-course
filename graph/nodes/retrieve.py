from typing import Any, Dict

from graph.state import GraphState
from ingestion import retriever


def retrieve(state: GraphState) -> Dict[str, Any]:
    print("----- RETRIEVE -----")
    question = state["question"]
    retrieved_docs = retriever.invoke(question)

    return {"question": question, "documents": retrieved_docs}
