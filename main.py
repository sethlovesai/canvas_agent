"""Terminal chat loop for the Student Assistant Agent (Day 1).

Run:  python main.py

IMPORTANT: load_dotenv() runs BEFORE importing the graph, because agent/graph.py
constructs the ChatOpenAI client at import time and needs OPENAI_API_KEY present.
"""

from dotenv import load_dotenv

load_dotenv()  # must happen before the graph import below

from langchain_core.messages import AIMessage, HumanMessage  # noqa: E402

from agent.graph import graph  # noqa: E402

EXIT_WORDS = {"exit", "quit", "q"}


def main() -> None:
    print("Student Assistant Agent — Day 1")
    print("Ask me about your Canvas assignments. Type 'exit' to quit.\n")

    # Conversation history persists across turns within a session.
    history: list = []

    while True:
        try:
            user_input = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye!")
            return

        if not user_input:
            continue
        if user_input.lower() in EXIT_WORDS:
            print("Goodbye!")
            return

        history.append(HumanMessage(content=user_input))

        # stream_mode="values" yields the full state after each node, so we can
        # watch the agent think (tool calls) and then print its final reply.
        final_state: dict = {}
        for state in graph.stream({"messages": history}, stream_mode="values"):
            final_state = state
            last = state["messages"][-1]
            tool_calls = getattr(last, "tool_calls", None)
            if isinstance(last, AIMessage) and tool_calls:
                names = ", ".join(tc["name"] for tc in tool_calls)
                print(f"  …calling tool: {names}")

        # Persist the full updated history (includes AI + tool messages).
        history = final_state.get("messages", history)

        # Print the agent's final text answer.
        answer = next(
            (m for m in reversed(history) if isinstance(m, AIMessage) and m.content),
            None,
        )
        print(f"\nAgent: {answer.content if answer else '(no response)'}\n")


if __name__ == "__main__":
    main()
