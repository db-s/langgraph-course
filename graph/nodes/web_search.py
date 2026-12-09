from dotenv import load_dotenv

load_dotenv()

from typing import Any, Dict

from langchain_core.documents import Document
from langchain_tavily import TavilySearch

from graph.state import GraphState

web_search_tool = TavilySearch(max_results=3)


def web_search(state: GraphState) -> Dict[str, Any]:
    print("----- WEB SEARCH -----")
    question = state["question"]
    documents = state["documents"]

    tavily_results = web_search_tool.invoke({"query": question})
    joined_tavily_results = "\n\n".join(
        [tr["content"] for tr in tavily_results["results"]]
    )
    web_results = Document(page_content=joined_tavily_results)

    if documents is not None:
        documents.append(web_results.page_content)
    else:
        documents = [web_results.page_content]

    return {"question": question, "documents": documents}


if __name__ == "__main__":
    web_search(state={"question": "agent memory", "documents": None})
