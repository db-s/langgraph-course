import os

from dotenv import load_dotenv

load_dotenv()

from langchain_core.tools import tool
from langchain_ollama import ChatOllama
from langchain_tavily import TavilySearch

# ==============================================================
# CUSTOM TOOL DEFINITION
# ==============================================================


# The @tool decorator is provided by LangChain.
#
# It converts a regular Python function into a LangChain-compatible
# tool that can be exposed to an LLM through tool/function calling.
#
# LangChain uses the following information to construct the tool
# definition and its input schema:
#
# 1. Function name:
#       Used as the name of the tool.
#
# 2. Function docstring:
#       Used to describe the purpose of the tool to the LLM.
#
# 3. Parameter names and type annotations:
#       Used to construct the tool's input argument schema.
#
# The LLM uses this metadata to determine when the tool should
# be called and what arguments should be provided.
@tool
def triple(num: float) -> float:
    """
    Triple number
    :param num: A number to triple
    :return: The triple of the input number
    """

    # Convert the input number into a floating-point value
    # using Python's built-in float() function.
    #
    # Multiply the converted number by 3 and return the result.
    #
    # Example:
    #     Input:  5
    #     Output: 15.0
    #
    # When this tool is executed within the ReAct workflow,
    # its result can be wrapped in a ToolMessage and added
    # to the graph's conversation state for further reasoning.
    return float(num) * 3


# ==============================================================
# TOOL REGISTRATION
# ==============================================================

# Create a list of all tools that will be made available to the LLM.
#
# This list contains both a prebuilt integration tool and a
# custom application-specific tool.
#
# TavilySearch:
#   A prebuilt web search tool that allows an AI agent to retrieve
#   information from the internet.
#
#   It is particularly useful when the user's question requires:
#
#   - Up-to-date information.
#   - Recent news or events.
#   - External knowledge.
#   - Information unavailable in the LLM's training data.
#
#   The max_results=1 parameter limits the maximum number of
#   search results returned by a search operation to one.
#
#   Tavily generally requires a valid TAVILY_API_KEY to
#   authenticate requests to its search API.
#
# triple:
#   The custom mathematical tool defined above using the
#   @tool decorator.
#
#   It allows the LLM to request the tripling of a numeric value
#   by delegating the calculation to a Python function.
#
# Additional tools can be registered by adding them to this list,
# without modifying the core LLM initialisation logic.
tools = [TavilySearch(max_results=1), triple]


# ==============================================================
# LLM INITIALIZATION AND TOOL BINDING
# ==============================================================

# Initialize an Ollama-backed chat model using LangChain's
# ChatOllama integration.
#
# ChatOllama provides an interface for communicating with
# language models served by Ollama.
#
# --------------------------------------------------------------
# Parameter: model
# --------------------------------------------------------------
#
# os.getenv("OLLAMA_MODEL") retrieves the model name from the
# environment variables loaded earlier using load_dotenv().
#
# Example .env configuration:
#
#     OLLAMA_MODEL=qwen3:8b
#
# The expression:
#
#     os.getenv("OLLAMA_MODEL") or ""
#
# returns the configured model name if it exists and is non-empty.
# Otherwise, it returns an empty string.
#
# This avoids passing None as the model name. However, an empty
# model name is not a valid model configuration and may cause
# an error when the model is invoked.
#
# --------------------------------------------------------------
# Parameter: temperature
# --------------------------------------------------------------
#
# Temperature controls the randomness of the LLM's output
# during text generation.
#
# Setting temperature=0 minimizes randomness and encourages
# more consistent and predictable responses.
#
# A low temperature is particularly useful for:
#
# - Structured output generation.
# - Tool/function calling.
# - Mathematical operations.
# - Instruction-following tasks.
# - Agentic workflows requiring predictable behaviour.
#
# However, temperature=0 does not guarantee that every
# invocation will produce an identical response.
#
# --------------------------------------------------------------
# Method: bind_tools()
# --------------------------------------------------------------
#
# The bind_tools() method binds the registered tool definitions
# to the chat model.
#
# It converts the available tools into structured schemas that
# can be included in requests sent to the underlying LLM.
#
# These schemas describe:
#
# - Tool names.
# - Tool descriptions.
# - Input parameters.
# - Parameter data types.
# - Required arguments.
#
# This allows a tool-calling-capable LLM to determine:
#
# 1. Whether an external tool is required.
# 2. Which available tool should be called.
# 3. What arguments should be passed to the selected tool.
# 4. Whether multiple tool calls should be generated.
#
# IMPORTANT:
# Binding tools does not execute the tools automatically.
#
# The LLM generates structured tool call requests as part of
# its AIMessage response.
#
# A separate execution component, such as LangGraph's ToolNode,
# is responsible for executing the requested tools and returning
# their results to the conversation state.
#
# The resulting tool-enabled model can be used by the agent
# reasoning node in a LangGraph ReAct workflow.
#
# The selected Ollama model must support tool/function calling
# for this mechanism to work correctly.
llm = ChatOllama(model=os.getenv("OLLAMA_MODEL") or "", temperature=0).bind_tools(tools)
