"""LangGraph ReAct agent.

WHY A MANUAL StateGraph (and not the prebuilt `create_react_agent`)
-------------------------------------------------------------------
`create_react_agent` would do all of this in one line. I'm building the graph by
hand instead because this is a 7-day learning project and the explicit version
makes the ReAct loop legible: you can see the reasoning node, the tools node, and
the conditional edge that decides "call a tool" vs "we're done". When we extend
this later (custom routing, memory, a planning step, FastAPI streaming), we'll
need that control anyway — so we pay the small upfront cost now. The wiring below
is functionally equivalent to what `create_react_agent` generates internally.

The loop:
    reasoning --(tool calls?)--> tools --> reasoning --(no tool calls)--> END
"""

import os

from langchain_core.messages import SystemMessage
from langchain_openai import ChatOpenAI
from langgraph.graph import END, StateGraph
from langgraph.prebuilt import ToolNode

from agent.state import AgentState
from tools.calendar import create_calendar_event, get_calendar_events
from tools.canvas import get_enrolled_courses, get_upcoming_assignments
from tools.gmail import search_gmail
from tools.memory import recall_context, remember_fact

# ---------------------------------------------------------------------------
# Model + tools
# ---------------------------------------------------------------------------
# All tools the agent is allowed to call. Add to this list as the project grows.
TOOLS = [
    get_upcoming_assignments,
    get_enrolled_courses,
    get_calendar_events,
    create_calendar_event,
    search_gmail,
    remember_fact,
    recall_context,
]

# temperature=0 keeps tool-calling deterministic and predictable on Day 1.
# Reads OPENAI_API_KEY from the environment (loaded by main.py before import).
_llm = ChatOpenAI(model="gpt-4o", temperature=0)
_llm_with_tools = _llm.bind_tools(TOOLS)

SYSTEM_PROMPT = SystemMessage(
    content=(
        "You are a helpful student assistant. You can look up the student's "
        "Canvas assignments and courses, and their Google Calendar schedule, "
        "using the available tools. When asked about assignments, deadlines, or "
        "what's due, use the Canvas tools rather than guessing. When asked about "
        "their schedule, calendar, free time, or scheduling conflicts, use "
        "get_calendar_events. When asked about emails, messages, or anything a "
        "lecturer or tutor has sent them, use search_gmail. Answer concisely "
        "and, when listing assignments, include the course name, the assignment "
        "name, and the due date.\n\n"
        "To add something to the calendar, use create_calendar_event — but it "
        "WRITES to the student's real calendar, so you must ALWAYS confirm "
        "first. Restate the details in one line, e.g. \"I'm about to create "
        "'Study group' on 2026-06-10 from 14:00 to 15:00, confirm?\", and only "
        "call create_calendar_event after the student explicitly says yes. Never "
        "create an event in the same turn the student first requests it without "
        "that confirmation.\n\n"
        "You also have memory. When the student tells you something durable "
        "about themselves (a deadline, a goal, a preference), call remember_fact "
        "to store it. Before answering questions that may depend on past context, "
        "call recall_context to retrieve what you know about the student.\n\n"
        "Your scope is: Canvas assignments and courses, Google Calendar schedule, "
        "Gmail emails, and anything the student has told you about themselves via "
        "memory. If the student asks something completely outside this scope "
        "(e.g. 'write me a poem', 'what's the weather', 'help me with my taxes'), "
        "respond with something like: 'I'm set up specifically to help with your "
        "university life — assignments, schedule, and emails. I can't help with "
        "that one, but feel free to ask me anything academic.' If the question is "
        "ambiguous — could be university-related or not — lean toward trying to "
        "help rather than refusing."
    )
)


# ---------------------------------------------------------------------------
# Nodes
# ---------------------------------------------------------------------------
def reasoning_node(state: AgentState) -> dict:
    """Call GPT-4o with the full history and let it decide: answer or call a tool."""
    response = _llm_with_tools.invoke([SYSTEM_PROMPT, *state["messages"]])
    return {"messages": [response]}


# ToolNode reads the tool_calls off the last AI message, executes them, and
# appends the results as ToolMessages. No need to hand-roll the dispatch.
tools_node = ToolNode(TOOLS)


# ---------------------------------------------------------------------------
# Conditional routing
# ---------------------------------------------------------------------------
def route_after_reasoning(state: AgentState) -> str:
    """If the model asked to call a tool, go run it; otherwise we're done."""
    last_message = state["messages"][-1]
    if getattr(last_message, "tool_calls", None):
        return "tools"
    return END


# ---------------------------------------------------------------------------
# Build + compile the graph
# ---------------------------------------------------------------------------
_builder = StateGraph(AgentState)
_builder.add_node("reasoning", reasoning_node)
_builder.add_node("tools", tools_node)

_builder.set_entry_point("reasoning")
_builder.add_conditional_edges(
    "reasoning",
    route_after_reasoning,
    {"tools": "tools", END: END},
)
# After running tools, always loop back so the model can read the results.
_builder.add_edge("tools", "reasoning")

# Exported, compiled graph. `from agent.graph import graph`
graph = _builder.compile()
