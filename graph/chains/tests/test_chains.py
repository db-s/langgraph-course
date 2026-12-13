from dotenv import load_dotenv

load_dotenv()

from pprint import pprint
from typing import List

from langchain_core.documents import Document

from graph.chains.generation import generation_chain
from graph.chains.hallucination_grader import (GradeHallucinations,
                                               hallucination_grader)
from graph.chains.retrieval_grader import GradeDocuments, retrieval_grader
from graph.chains.router import RouteQuery, question_router
from ingestion import retriever


def format_docs(docs: List[Document]) -> str:
    return "\n\n".join(doc.page_content for doc in docs)


def test_retrieval_grader_answer_yes() -> None:
    question = "agent memory"
    docs = retriever.invoke(question)
    doc_text = docs[0].page_content

    res: GradeDocuments = retrieval_grader.invoke(
        {"question": question, "document": doc_text}
    )

    assert res.binary_score == "yes"


def test_retrieval_grader_answer_no() -> None:
    question = "agent memory"
    irrelevant_question = "how to make a pizza"
    docs = retriever.invoke(question)
    doc_text = docs[0].page_content

    res: GradeDocuments = retrieval_grader.invoke(
        {"question": irrelevant_question, "document": doc_text}
    )

    assert res.binary_score == "no"


def test_generation_chain() -> None:
    question = "agent memory"
    docs = retriever.invoke(question)
    generation = generation_chain.invoke({"context": docs, "question": question})
    pprint(generation)


def test_hallucination_grader_answer_yes() -> None:
    question = "agent memory"
    docs = retriever.invoke(question)
    formatted_docs = format_docs(docs)

    generation = generation_chain.invoke(
        {"context": formatted_docs, "question": question}
    )

    res: GradeHallucinations = hallucination_grader.invoke(
        {"documents": formatted_docs, "generation": generation}
    )

    assert res.binary_score


def test_hallucination_grader_answer_no() -> None:
    question = "agent memory"
    docs = retriever.invoke(question)

    res: GradeHallucinations = hallucination_grader.invoke(
        {
            "documents": format_docs(docs),
            "generation": "In order to make pizza, we need to first start with the dough.",
        }
    )

    assert not res.binary_score


def test_router_to_vectorstore() -> None:
    question = "agent memory"

    res: RouteQuery = question_router.invoke({"question": question})

    assert res.datasource == "vectorstore"


def test_router_to_websearch() -> None:
    question = "how to make a pizza"

    res: RouteQuery = question_router.invoke({"question": question})

    assert res.datasource == "websearch"
