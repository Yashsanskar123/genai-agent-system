import os
import json
from dotenv import load_dotenv

from langchain_groq import ChatGroq
from langchain_core.tools import tool
from langchain_core.messages import HumanMessage

# =========================
# 🔐 LOAD ENV
# =========================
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
# 🛠️ TOOLS
# =========================
@tool
def check_order(order_id: str) -> str:
    """Check order status"""
    return f"Order {order_id} is marked as DAMAGED"


@tool
def refund_tool(order_id: str) -> str:
    """Process refund"""
    return f"Refund processed for order {order_id}"


tools = {
    "check_order": check_order,
    "refund_tool": refund_tool
}

# =========================
# 🧠 HELPER: JSON EXTRACTOR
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
# 🧠 STATE
# =========================
def init_state(query):
    return {
        "query": query,
        "plan": [],
        "valid": False,
        "feedback": "",
        "results": [],
        "iterations": 0
    }


# =========================
# 🧠 PLANNER NODE
# =========================
def planner_node(state):
    print("\n🧠 PLANNER NODE")

    prompt = f"""
Create a step-by-step plan using tools.

Available tools:
- check_order
- refund_tool

STRICT RULES:
- Use ONLY these tools
- Input must be STRING (order_id only)
- No extra fields
- No explanations

Return ONLY JSON:

{{
  "steps": [
    {{"tool": "check_order", "input": "1234"}},
    {{"tool": "refund_tool", "input": "1234"}}
  ]
}}

Query:
{state["query"]}
"""

    response = planner_llm.invoke([HumanMessage(content=prompt)])
    raw = response.content.strip()

    print("🔍 RAW PLAN:\n", raw)

    parsed = extract_json(raw)

    if parsed and "steps" in parsed:
        state["plan"] = parsed["steps"]
    else:
        state["plan"] = []

    return state


# =========================
# 🧪 CRITIC NODE
# =========================
def critic_node(state):
    print("\n🧪 CRITIC NODE")

    prompt = f"""
You are a JSON validator.

Important:
- You MUST return ONLY JSON
- DO NOT write code
- DO NOT explain anything
- DO NOT use markdown
- DO NOT add backticks

Rules:
- Only tools: check_order, refund_tool
- Input must be string
- No extra tools
- No extra fields

Return ONLY JSON:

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
        state["valid"] = parsed.get("valid", False)
        state["feedback"] = parsed.get("feedback", "")
    else:
        print("CRITIC FAILED -> forcing simle validation")
        state["valid"] = len(state["plan"]) > 0
        state["feedback"] = "Fallback validation"

    return state


# =========================
# ⚙️ EXECUTOR NODE
# =========================
def executor_node(state):
    print("\n⚙️ EXECUTOR NODE")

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

    state["results"] = results
    return state


# =========================
# 💀 FINAL NODE
# =========================
def final_node(state):
    print("\n💀 FINAL NODE")

    prompt = f"""
You are a professional support assistant.

Use ONLY tool results.
Do NOT assume anything extra.

Query:
{state["query"]}

Tool Results:
{state["results"]}

Generate a clear, concise response.
"""

    response = executor_llm.invoke([HumanMessage(content=prompt)])
    return response.content


# =========================
# 🔀 ROUTER
# =========================
def router(state):
    if state["valid"]:
        return "executor"
    return "planner"


# =========================
# 🚀 GRAPH EXECUTION
# =========================
def run_graph(query):
    state = init_state(query)

    current_node = "planner"

    for i in range(5):
        state["iterations"] += 1
        print(f"\n🔁 Iteration {state['iterations']}")

        if current_node == "planner":
            state = planner_node(state)
            current_node = "critic"

        elif current_node == "critic":
            state = critic_node(state)

            if state["valid"]:
                current_node = "executor"
            else:
                print("⚠️ Plan invalid, retrying...")
                current_node = "planner"

        elif current_node == "executor":
            state = executor_node(state)
            return final_node(state)

    return "❌ Graph failed after max iterations"


# =========================
# 🧪 TEST
# =========================
if __name__ == "__main__":
    query = "My order 1234 is damaged, process refund"

    result = run_graph(query)

    print("\n🚀 FINAL OUTPUT:\n")
    print(result)