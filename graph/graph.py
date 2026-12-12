from dotenv import load_dotenv

load_dotenv()

from langgraph.graph import END, StateGraph

from graph.consts import GENERATE, GRADE_DOCUMENTS, RETRIEVE, WEB_SEARCH
from graph.nodes import *
from graph.state import GraphState


def decide_to_generate(state: GraphState):
    print("----- ASSESS GRADED DOCUMENTS -----")

    if state["web_search"]:
        print(
            "----- DECISION: NOT ALL DOCUMENTS ARE IRRELEVANT TO THE QUESTION, INCLUDE WEB SEARCH"
        )
        return WEB_SEARCH
    else:
        print("----- DECISION: GENERATE -----")
        return GENERATE


workflow = StateGraph(GraphState)

workflow.add_node(RETRIEVE, retrieve)
workflow.add_node(GRADE_DOCUMENTS, grade_documents)
workflow.add_node(GENERATE, generate)
workflow.add_node(WEB_SEARCH, web_search)

workflow.set_entry_point(RETRIEVE)

workflow.add_edge(RETRIEVE, GRADE_DOCUMENTS)
workflow.add_conditional_edges(
    GRADE_DOCUMENTS, decide_to_generate, {GENERATE: GENERATE, WEB_SEARCH: WEB_SEARCH}
)
workflow.add_edge(WEB_SEARCH, GENERATE)
workflow.add_edge(GENERATE, END)

app = workflow.compile()
