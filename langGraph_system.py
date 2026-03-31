import os
import json
from typing import TypedDict, List

from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_core.tools import tool
from langchain_core.messages import HumanMessage

from langgraph.graph import StateGraph, END

load_dotenv()

# =========================
# 🔥 LLMs
# =========================
planner_llm = ChatGroq(
    model="llama-3.1-8b-instant",
    temperature=0,
    api_key=os.getenv("GROQ_API_KEY")
)

critic_llm = ChatGroq(
    model="llama-3.1-8b-instant",
    temperature=0,
    api_key=os.getenv("GROQ_API_KEY")
)

executor_llm = ChatGroq(
    model="llama-3.1-8b-instant",
    temperature=0,
    api_key=os.getenv("GROQ_API_KEY")
)

# =========================
# 🧠 STATE
# =========================
class AgentState(TypedDict):
    query: str
    plan: List[dict]
    valid: bool
    results: List[str]
    feedback: str
    iterations: int
    final: str


# =========================
# 🧠 JSON HELPER
# =========================
def extract_json(raw):
    try:
        raw = raw.replace("```json", "").replace("```python", "").replace("```", "")
        start = raw.find("{")
        end = raw.rfind("}") + 1
        return json.loads(raw[start:end])
    except:
        return None


# =========================
# 🛠️ TOOLS
# =========================
@tool
def check_order(order_id: str) -> str:
    """Check the status of an order"""
    return f"Order {order_id} is DAMAGED"


@tool
def refund_tool(order_id: str) -> str:
    """Process a refund for an order"""
    return f"Refund processed for order {order_id}"


tools = {
    "check_order": check_order,
    "refund_tool": refund_tool
}

# =========================
# 🧠 PLANNER NODE
# =========================
def planner_node(state: AgentState):
    print("\n🧠 PLANNER")

    state["iterations"] += 1

    # 🔥 SAFETY EXIT
    if state["iterations"] > 4:
        print("⚠️ Max iterations reached → forcing execution")
        return {**state, "valid": True}

    prompt = f"""
You are a planning agent.

Create a plan using ONLY these tools:
- check_order
- refund_tool

STRICT RULES:
- Input must be STRING
- No extra fields
- No explanation

Return ONLY JSON:

{{
  "steps": [
    {{"tool": "check_order", "input": "1234"}},
    {{"tool": "refund_tool", "input": "1234"}}
  ]
}}

Query:
{state["query"]}

Feedback:
{state.get("feedback", "")}
"""

    response = planner_llm.invoke([HumanMessage(content=prompt)])
    raw = response.content.strip()

    print("🔍 RAW PLAN:\n", raw)

    parsed = extract_json(raw)

    if parsed and "steps" in parsed:
        return {**state, "plan": parsed["steps"]}
    return {**state, "plan": []}


# =========================
# 🧪 CRITIC NODE
# =========================
def critic_node(state: AgentState):
    print("\n🧪 CRITIC")

    prompt = f"""
You are a strict JSON validator.

IMPORTANT:
- ONLY return JSON
- DO NOT write code
- DO NOT explain
- NO markdown

Rules:
- Allowed tools: check_order, refund_tool
- Input must be string
- No extra fields

Return ONLY:

{{
  "valid": true,
  "feedback": ""
}}

OR

{{
  "valid": false,
  "feedback": "reason"
}}

Plan:
{state["plan"]}
"""

    response = critic_llm.invoke([HumanMessage(content=prompt)])
    raw = response.content.strip()

    print("🔍 RAW CRITIC:\n", raw)

    parsed = extract_json(raw)

    if parsed:
        return {
            **state,
            "valid": parsed.get("valid", False),
            "feedback": parsed.get("feedback", "")
        }

    # 🔥 FALLBACK VALIDATION (VERY IMPORTANT)
    print("⚠️ Critic failed → fallback validation")

    if state["plan"]:
        return {**state, "valid": True, "feedback": "fallback"}
    
    return {**state, "valid": False, "feedback": "invalid plan"}


# =========================
# ⚙️ EXECUTOR NODE
# =========================
def executor_node(state: AgentState):
    print("\n⚙️ EXECUTOR")

    results = []

    for i, step in enumerate(state["plan"]):
        tool_name = step.get("tool")
        tool_input = step.get("input")

        print(f"→ Step {i+1}: {tool_name}")

        if tool_name in tools:
            result = tools[tool_name].invoke(tool_input)
            print("📦", result)
            results.append(result)
        else:
            print("❌ Unknown tool")

    return {**state, "results": results}


# =========================
# 💀 FINAL NODE
# =========================
def final_node(state: AgentState):
    print("\n💀 FINAL")

    prompt = f"""
You are a professional support assistant.

Use ONLY tool results.
Do NOT assume anything extra.

Query:
{state["query"]}

Results:
{state["results"]}

Generate a clear response.
"""

    response = executor_llm.invoke([HumanMessage(content=prompt)])
    state["final"] = response.content
    return state   

# =========================
# 🔀 ROUTER
# =========================
def route(state: AgentState):
    if state["valid"]:
        return "executor"

    if state["iterations"] > 4:
        return "executor"

    return "planner"


# =========================
# 🚀 BUILD GRAPH
# =========================
builder = StateGraph(AgentState)

builder.add_node("planner", planner_node)
builder.add_node("critic", critic_node)
builder.add_node("executor", executor_node)
builder.add_node("final", final_node)

builder.set_entry_point("planner")

builder.add_edge("planner", "critic")

builder.add_conditional_edges(
    "critic",
    route,
    {
        "planner": "planner",
        "executor": "executor"
    }
)

builder.add_edge("executor", "final")
builder.add_edge("final", END)

graph = builder.compile()

# =========================
# 🧪 TEST
# =========================
if __name__ == "__main__":
    result = graph.invoke({
        "query": "My order 1234 is damaged, process refund",
        "plan": [],
        "valid": False,
        "results": [],
        "feedback": "",
        "iterations": 0
    })

    print("\n🚀 FINAL OUTPUT:\n")
    print(result["final"])