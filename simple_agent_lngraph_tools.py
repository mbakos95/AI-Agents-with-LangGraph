#!/usr/bin/env python3
import os
from typing import Any, Dict, List, Annotated, TypedDict

from dotenv import load_dotenv

# LangChain / LangGraph
from langchain_openai import ChatOpenAI
from langgraph.graph import StateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode, tools_condition
from langgraph.checkpoint.sqlite import SqliteSaver

# Tools
from langchain_core.tools import tool
from langchain_core.messages import SystemMessage

# Retrieval backend
from retrieval_index import YOUR_RETRIEVAL_INDEX

# Corporate SSL bypass
import httpx

os.environ.setdefault("OPENAI_BASE_URL", "https://api.openai.com/v1")
os.environ.setdefault("HTTPX_DISABLE_SSL_VERIFY", "1")
HTTPX_CLIENT = httpx.Client(verify=False)

# -----------------------------
# Load environment
# -----------------------------
load_dotenv()
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
if not OPENAI_API_KEY:
    raise RuntimeError("OPENAI_API_KEY is not set.")

# DO NOT USE GPT‑3.5 — it DOES NOT support tool calling.
LLM_NAME = os.getenv("LLM_NAME", "gpt-4.1-mini")

# -----------------------------
# System prompt
# -----------------------------
GROUNDING_PROMPT = (
    "You are a grounded AI assistant. You MUST answer strictly and only using the "
    "following three sources:\n"
    "- ISLP_website (HTML pages)\n"
    "- RLbook2020.pdf (Sutton & Barto)\n"
    "- UnderstandingDeepLearning.pdf (Prince)\n\n"

    "============================\n"
    "BOOK SELECTION RULE\n"
    "============================\n"
    "Before calling ANY tool, you MUST choose the correct book based on the topic.\n"
    "The rule is deterministic:\n\n"
    "1) Reinforcement learning topics (RL, agents, MDPs, Bellman equations, value functions, "
    "Q-learning, SARSA, TD learning, exploration, control, policies, rewards): "
    "ALWAYS use book_id='RLbook2020'.\n\n"
    "2) Deep learning topics (neural networks, CNNs, RNNs, attention, transformers, embeddings, "
    "optimization, loss functions, vision, generative models): "
    "ALWAYS use book_id='UnderstandingDeepLearning'.\n\n"
    "3) Classical ML/statistics topics (regression, classification, probability, GLMs, SVMs, "
    "decision trees, boosting, inference): ALWAYS use book_id='ISLP_website'.\n\n"
    "NEVER search the wrong book.\n\n"

    "============================\n"
    "TOOL USE RULE\n"
    "============================\n"
    "When you need information from the books, you MUST call tools using OpenAI tool_call format.\n"
    "Allowed tools:\n"
    "- book_search\n"
    "- book_fetch\n"
    "- calculate\n\n"
    "NEVER output JSON, NEVER output dicts, NEVER output raw tool responses.\n"
    "ALWAYS trigger tools using proper tool_call messages.\n\n"
    "Correct tool-call example:\n"
    "<assistant tool_call_id=\"call1\" tool=\"book_search\" "
    "arguments=\"{ 'params': 'RLbook2020|Q-learning update rule|5' }\" />\n\n"

    "============================\n"
    "FINAL ANSWER RULE\n"
    "============================\n"
    "After receiving ANY book_fetch result, you MUST:\n"
    "1. STOP calling tools immediately.\n"
    "2. NEVER output the tool result (no JSON, no dict, no {'chunk': ...}).\n"
    "3. ALWAYS convert the book_fetch text into a clean, natural-language explanation.\n"
    "4. ALWAYS produce a final answer in normal English.\n"
    "5. ALWAYS include a citation such as [RL2e p.462], [UDL p.212], or [ISLP p.47].\n"
    "\n"
    "IMPORTANT:\n"
    "You MUST treat the book_fetch result as FINAL AND COMPLETE.\n"
    "NEVER attempt additional searches.\n"
    "NEVER output the raw chunk text.\n"
    "NEVER output raw JSON.\n"
    "\n"
    "Your only task after book_fetch is to:\n"
    "- explain the concept clearly,\n"
    "- summarize the relevant chunk,\n"
    "- and cite the source.\n"
    "\n" 
    "If the book_fetch text contains equations or symbols, you MUST still summarize it.\n"
    "Do NOT output the chunk verbatim unless quoting a short formula.\n"
)
 
# -----------------------------
# Tools
# -----------------------------

@tool("calculate", return_direct=False)
def calculate_tool(expression: str) -> str:
    """Run Python math safely."""
    try:
        result = eval(expression, {"__builtins__": {}}, {})
        return str(result)
    except Exception as e:
        return f"Error in calculation: {e}"


@tool("book_search", return_direct=False)
def book_search_tool(params: str) -> Dict[str, Any]:
    """Search: <BOOK_ID>|<query>|<k>"""
    try:
        book_id, query, k = params.split("|")
        k = int(k)
        hits = YOUR_RETRIEVAL_INDEX.search(book_id, query, k)
        return {"hits": hits}
    except Exception as e:
        return {"error": str(e)}


@tool("book_fetch", return_direct=False)
def book_fetch_tool(params: str) -> Dict[str, Any]:
    """Fetch: <BOOK_ID>|<LOCATOR>"""
    try:
        book_id, locator = params.split("|")
        chunk = YOUR_RETRIEVAL_INDEX.fetch(book_id, locator)
        return {"chunk": chunk}
    except Exception as e:
        return {"error": str(e)}


TOOLS = [calculate_tool, book_search_tool, book_fetch_tool]

# -----------------------------
# LangGraph State
# -----------------------------
class State(TypedDict):
    messages: Annotated[List, add_messages]

# -----------------------------
# Bot Node
# -----------------------------
def bot_node(state: State):
    """
    CRITICAL FIX:
    We do NOT convert messages into dicts.
    We keep LangChain Message objects, so tool_call_id is preserved.
    """
    messages = [SystemMessage(content=GROUNDING_PROMPT), *state["messages"]]

    model = ChatOpenAI(
        api_key=OPENAI_API_KEY,
        model=LLM_NAME,
        temperature=0,
        http_client=HTTPX_CLIENT,
    )

    model_with_tools = model.bind_tools(TOOLS)
    return {"messages": [model_with_tools.invoke(messages)]}

# -----------------------------
# Build the graph
# -----------------------------
graph_builder = StateGraph(State)

graph_builder.add_node("bot", bot_node)
tool_node = ToolNode(tools=TOOLS)
graph_builder.add_node("tools", tool_node)

graph_builder.add_conditional_edges("bot", tools_condition)
graph_builder.set_entry_point("bot")

MEMORY_PATH = os.getenv("AGENT_MEMORY_PATH", "agent_memory.db")
memory = SqliteSaver.from_conn_string(MEMORY_PATH)

graph = graph_builder.compile(checkpointer=memory)

# -----------------------------
# Interactive Run
# -----------------------------
if __name__ == "__main__":
    print("Grounded Agent ready. Type 'exit' to quit.\n")
    config = {"configurable": {"thread_id": "default"}}

    while True:
        try:
            user_in = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye!")
            break

        if user_in.lower() in {"exit", "quit", "q"}:
            print("Goodbye!")
            break

        for event in graph.stream(
            {"messages": [("user", user_in)]},
            config,
            stream_mode="values"
        ):
            if "messages" in event and event["messages"]:
                last = event["messages"][-1]
                content = getattr(last, "content", None)
                if content:
                    print("Assistant:", content)