from dotenv import load_dotenv

load_dotenv()

from typing import Hashable, Literal

from langgraph.graph import END, StateGraph

from graph.chains.answer_grader import answer_grader
from graph.chains.hallucination_grader import hallucination_grader
from graph.chains.router import RouteQuery, question_router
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


def grade_generation_grounded_in_documents_and_question(
    state: GraphState,
) -> Literal["useful", "not useful", "not supported"]:
    print("----- CHECK HALLUCINATION -----")

    question = state["question"]
    documents = state["documents"]
    generation = state["generation"]

    score = hallucination_grader.invoke(
        {"documents": documents, "generation": generation}
    )

    if hallucination_grade := score.binary_score:
        print("----- DECISION: GENERATION IS GROUNDED IN DOCUMENTS -----")
        print("----- GRADE GENERATION VS QUESTION -----")
        score = answer_grader.invoke({"question": question, "generation": generation})
        if answer_grade := score.binary_score:
            print("----- DECISION: GENERATION ADDRESSES QUESTION -----")
            return "useful"
        else:
            print("----- DECISION: GENERATION DOES NOT ADDRESS QUESTION -----")
            return "not useful"
    else:
        print("----- DECISION: GENERATION IS NOT GROUNDED IN DOCUMENTS -----")
        return "not supported"


def route_question(state: GraphState):
    print("----- ROUTING: ROUTE QUESTION -----")
    question = state["question"]
    source: RouteQuery = question_router.invoke({"question": question})

    if source.datasource == "websearch":
        print("----- ROUTING: ROUTE QUESTION TO WEB SEARCH -----")
        return WEB_SEARCH
    else:
        print("----- ROUTING: ROUTE QUESTION TO RAG -----")
        return RETRIEVE


workflow = StateGraph(GraphState)

workflow.add_node(RETRIEVE, retrieve)
workflow.add_node(GRADE_DOCUMENTS, grade_documents)
workflow.add_node(GENERATE, generate)
workflow.add_node(WEB_SEARCH, web_search)

# workflow.set_entry_point(RETRIEVE)
workflow.set_conditional_entry_point(
    route_question,
    path_map=dict[Hashable, str]({RETRIEVE: RETRIEVE, WEB_SEARCH: WEB_SEARCH}),
)

workflow.add_edge(RETRIEVE, GRADE_DOCUMENTS)
workflow.add_conditional_edges(
    GRADE_DOCUMENTS,
    decide_to_generate,
    path_map=dict[Hashable, str]({GENERATE: GENERATE, WEB_SEARCH: WEB_SEARCH}),
)
workflow.add_conditional_edges(
    GENERATE,
    grade_generation_grounded_in_documents_and_question,
    path_map=dict[Hashable, str](
        {"not supported": GENERATE, "not useful": WEB_SEARCH, "useful": END}
    ),
)
workflow.add_edge(WEB_SEARCH, GENERATE)
workflow.add_edge(GENERATE, END)

app = workflow.compile()
