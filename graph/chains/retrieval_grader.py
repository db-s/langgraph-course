import os
from typing import Literal

from langchain_core.prompts import ChatPromptTemplate
from langchain_ollama import ChatOllama
from pydantic import BaseModel, Field

llm = ChatOllama(model=os.getenv("OLLAMA_MODEL") or "")


class GradeDocuments(BaseModel):
    """Binary score for relevance check on retrieved documents."""

    binary_score: Literal["yes", "no"] = Field(
        description="Return 'yes' if the document is relevant, otherwise 'no'."
    )


structured_llm_grader = llm.with_structured_output(GradeDocuments)  # include_raw=True

SYSTEM_PROMPT = """
You are a grader assessing relevance of a retrieved document to a user question.

If the document contains keyword(s) or semantic meaning related to the question, grade it as relevant.

Give a binary score 'yes' or 'no' score to indicate whether the document is relevant to the question.
"""

grade_prompt = ChatPromptTemplate.from_messages(
    [
        ("system", SYSTEM_PROMPT),
        (
            "human",
            """
            <RetrievedDocument>
            {document} 
            </RetrievedDocument>
            
            <UserQuestion>
            {question}
            </UserQuestion>
            """,
        ),
    ]
)

retrieval_grader = grade_prompt | structured_llm_grader
