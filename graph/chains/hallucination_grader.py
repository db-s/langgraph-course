import os

from dotenv import load_dotenv

load_dotenv()

from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnableSequence
from langchain_ollama import ChatOllama
from pydantic import BaseModel, Field

llm = ChatOllama(model=os.getenv("OLLAMA_MODEL") or "")


class GradeHallucinations(BaseModel):
    """Binary score for hallucination present in generated answer."""

    binary_score: bool = Field(
        description="Whether hallucination is present in the answer"
    )


structured_llm_grader = llm.with_structured_output(GradeHallucinations)

SYSTEM_PROMPT = """
You are a grader assessing whether an LLM generation is grounded in / supported by a set of retrieved facts.

Give a binary score (boolean) True or False. True means that the answer is grounded in / supported by the set of facts.
"""

hallucination_prompt = ChatPromptTemplate.from_messages(
    [
        ("system", SYSTEM_PROMPT),
        (
            "human",
            """
             <SetOfFacts>
             {documents}
             </SetOfFacts>
             
             <LLMGeneration>
             {generation}
             </LLMGeneration>
             """,
        ),
    ]
)

hallucination_grader: RunnableSequence = hallucination_prompt | structured_llm_grader
