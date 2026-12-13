import os

from dotenv import load_dotenv

load_dotenv()

from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnableSequence
from langchain_ollama import ChatOllama
from pydantic import BaseModel, Field


class GradeAnswer(BaseModel):
    binary_score: bool = Field(description="Whether the answer addresses the question.")


llm = ChatOllama(model=os.getenv("OLLAMA_MODEL") or "")
structured_llm_grader = llm.with_structured_output(GradeAnswer)

SYSTEM_PROMPT = """
You are a grader assessing whether an answer addresses / resolves a question.

Give binary score (boolean) True or False. True means that the answer addresses the question.
"""

answer_prompt = ChatPromptTemplate.from_messages(
    [
        ("system", SYSTEM_PROMPT),
        (
            "human",
            """
            <UserQuestion>
            {question}
            </UserQuestion>
            
            <LLMGeneration>
            {generation}
            </LLMGeneration>
            """,
        ),
    ]
)

answer_grader: RunnableSequence = answer_prompt | structured_llm_grader
