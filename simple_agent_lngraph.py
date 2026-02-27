#!/usr/bin/env python3
import os
from typing import Annotated, List, TypedDict

import httpx
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langgraph.graph import StateGraph
from langgraph.graph.message import add_messages

# -----------------------------
# Load environment
# -----------------------------
load_dotenv()

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
if not OPENAI_API_KEY:
    raise RuntimeError("OPENAI_API_KEY is not set in environment or .env")

# Optional: you can leave this unset; included here for clarity
os.environ.setdefault("OPENAI_BASE_URL", "https://api.openai.com/v1")

# Corporate proxy workaround: disable SSL verification in httpx
# (Use only in trusted corporate environments)
HTTPX_CLIENT = httpx.Client(verify=False)

LLM_NAME = os.getenv("LLM_NAME", "gpt-4.1-mini")

# Create ONE model instance with SSL verification disabled
MODEL = ChatOpenAI(
    api_key=OPENAI_API_KEY,
    model=LLM_NAME,
    temperature=0,
    http_client=HTTPX_CLIENT,
)
 
# -----------------------------
# Graph state
# -----------------------------
class State(TypedDict):
    messages: Annotated[List, add_messages]  # Accumulates conversational messages

# -----------------------------
# Bot node (no tools)
# -----------------------------
def bot(state: State):
    """Single-node chatbot that simply calls the LLM with the running messages."""
    # Reuse the MODEL with SSL disabled
    return {"messages": [MODEL.invoke(state["messages"])]}
 
# -----------------------------
# Build and compile the graph
# -----------------------------
graph_builder = StateGraph(State)
graph_builder.add_node("bot", bot)
graph_builder.set_entry_point("bot")
graph_builder.set_finish_point("bot")
graph = graph_builder.compile()

# -----------------------------
# Interactive CLI loop
# -----------------------------
if __name__ == "__main__":
    print("Minimal LangGraph chat ready. Type 'exit' to quit.\n")
    while True:
        try:
            user_in = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye!")
            break
        if user_in.lower() in {"exit", "quit", "q"}:
            print("Goodbye!")
            break

        for event in graph.stream({"messages": ("user", user_in)}):
            for value in event.values():
                try:
                    print("Assistant:", value["messages"][-1].content)
                except Exception:
                    pass