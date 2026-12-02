import os
from typing import Annotated, List, Sequence, TypedDict

from dotenv import load_dotenv

load_dotenv()

from langchain_core.messages import BaseMessage, HumanMessage
from langgraph.graph import END, StateGraph
from langgraph.graph.message import add_messages

from chains import generate_chain, reflect_chain


class MessageGraph(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]


REFLECT = "reflect"
GENERATE = "generate"
MAX_MESSAGES_LENGTH = 6


def generation_node(state: MessageGraph):
    return {"messages": [generate_chain.invoke({"messages": state["messages"]})]}


def reflection_node(state: MessageGraph):
    response = reflect_chain.invoke({"messages": state["messages"]})
    return {"messages": [HumanMessage(content=response.content)]}


def should_continue(state: MessageGraph):
    if len(state["messages"]) > MAX_MESSAGES_LENGTH:
        return END
    return REFLECT


# builder = MessageGraph()
builder = StateGraph(state_schema=MessageGraph)

builder.add_node(GENERATE, generation_node)
builder.add_node(REFLECT, reflection_node)
builder.set_entry_point(GENERATE)

builder.add_conditional_edges(GENERATE, should_continue, {END: END, REFLECT: REFLECT})
builder.add_edge(REFLECT, GENERATE)


def main():
    print("Hello LangGraph Reflection Agent")
    graph = builder.compile()
    graph.get_graph().draw_mermaid_png(output_file_path="graph.png")
    graph.get_graph().print_ascii()

    inputs = HumanMessage(content="""
        Make this tweet better:
                    @LangChainAI
        - newly tool calling feature is seriously underrated.
        
        After a long wait, it's here- making the implementation of agents across different models with function calling - super easy.
        
        Made a video covering their newest blog post
        
        """)
    response = graph.invoke({"messages": [inputs]})
    print(response)


if __name__ == "__main__":
    main()
