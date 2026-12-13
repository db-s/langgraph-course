import os

from dotenv import load_dotenv

load_dotenv()

from typing import Literal

from langchain_core.prompts import ChatPromptTemplate
from langchain_ollama import ChatOllama
from pydantic import BaseModel, Field


class RouteQuery(BaseModel):
    """Route a user query to the most relevant datasource."""

    datasource: Literal["vectorstore", "websearch"] = Field(
        description="Given a user question, choose to route it to web search or a vector store."
    )


llm = ChatOllama(model=os.getenv("OLLAMA_MODEL") or "")
structured_llm_output = llm.with_structured_output(RouteQuery)

SYSTEM_PROMPT = """
You are an expert at routing a user question to a vector store or web search.

The vector store contains documents related to agents, prompt engineering, and adversarial attacks.

Use the vector store for questions on these topics. For everything else, use web search.
"""

route_prompt = ChatPromptTemplate.from_messages(
    [
        ("system", SYSTEM_PROMPT),
        (
            "human",
            """
            <Question>
            {question}
            </Question>
            """,
        ),
    ]
)

question_router = route_prompt | structured_llm_output
