from typing import List, NotRequired, TypedDict


class GraphState(TypedDict):
    """
    Represents the state of the graph.

    Attributes:
        question: question
        generation: LLM generated answer
        web_search: whether to add search
        documents: list of documents
    """

    question: str
    generation: NotRequired[str]
    web_search: NotRequired[bool]
    documents: NotRequired[List[str]]
