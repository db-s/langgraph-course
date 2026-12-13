from typing import Any, Dict

from graph.chains.retrieval_grader import retrieval_grader
from graph.state import GraphState


def grade_documents(state: GraphState) -> Dict[str, Any]:
    """
    Determines whether the retrieved documents are relevant to the user's question.
    If any document is not relevant, a flag will be set to run web search.

    Args:
        state (dict): The current graph state.

    Returns:
        state (dict): Filtered out irrelevant documents and updated web_search state.
    """

    print("============= CHECK DOCUMENT RELEVANCE TO QUESTION =============")
    question = state["question"]
    documents = state["documents"]

    filtered_docs = []
    web_search = False

    for document in documents:
        score = retrieval_grader.invoke(
            {"question": question, "document": document, "web_search": web_search}
        )
        grade = score.binary_score

        if grade.lower() == "yes":
            print("----- GRADE: DOCUMENT RELEVANT -----")
            filtered_docs.append(document)
        else:
            print("----- GRADE: DOCUMENT NOT RELEVANT -----")
            web_search = True
            continue

    return {"question": question, "documents": filtered_docs, "web_search": web_search}
