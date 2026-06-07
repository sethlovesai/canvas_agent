"""Typed state for the agent graph.

The whole conversation lives in `messages`. The `add_messages` reducer is what
lets each node *append* to the history instead of overwriting it — when a node
returns {"messages": [new_msg]}, LangGraph merges it onto the existing list
(and handles message-id de-duplication for us).
"""

from typing import Annotated, TypedDict

from langchain_core.messages import BaseMessage
from langgraph.graph.message import add_messages


class AgentState(TypedDict):
    """Single source of truth passed between every node in the graph."""

    messages: Annotated[list[BaseMessage], add_messages]
