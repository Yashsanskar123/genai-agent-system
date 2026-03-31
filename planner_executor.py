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
# 🔥 LLMs (Planner + Executor)
# =========================
planner_llm = ChatGroq(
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
# 🧠 PLANNER AGENT
# =========================
def create_plan(query):
    prompt = f"""
You are a planning agent.

Break the task into steps.

Available tools:
- check_order
- refund_tool

Return ONLY VALID JSON.
Do NOT add any explanation or text.

Format:
{{
  "steps": [
    {{"tool": "check_order", "input": "order_id"}},
    {{"tool": "refund_tool", "input": "order_id"}}
  ]
}}

Rules:
- Always check_order first
- Then refund_tool if needed
- Extract order_id from query

Query:
{query}
"""

    response = planner_llm.invoke([HumanMessage(content=prompt)])

    raw = response.content.strip()

    print("\n🔍 RAW PLAN OUTPUT:\n", raw)

    # ✅ Robust JSON extraction
    try:
        start = raw.find("{")
        end = raw.rfind("}") + 1
        clean_json = raw[start:end]

        plan = json.loads(clean_json)
        return plan.get("steps", [])

    except Exception as e:
        print("⚠️ Plan parsing failed:", e)
        return []


# =========================
# ⚙️ EXECUTOR AGENT
# =========================
def execute_plan(steps):
    results = []

    for i, step in enumerate(steps):
        tool_name = step.get("tool")
        tool_input = step.get("input")

        print(f"\n⚙️ Executing Step {i+1}: {tool_name}")

        if tool_name in tools:
            result = tools[tool_name].invoke(tool_input)
            print(f"📦 Result: {result}")
            results.append(result)
        else:
            print("❌ Unknown tool")

    return results


# =========================
# 💀 FINAL RESPONSE GENERATOR
# =========================
def generate_final_response(query, results):
    prompt = f"""
You are a professional customer support assistant.

User Query:
{query}

Tool Results:
{results}

Generate a helpful, polite, and professional response.
"""

    response = executor_llm.invoke([HumanMessage(content=prompt)])
    return response.content


# =========================
# 🚀 MAIN SYSTEM
# =========================
def run_system(query):
    print("\n🧠 Creating Plan...")
    steps = create_plan(query)

    print("\n📋 PLAN:")
    print(steps)

    print("\n⚙️ Executing Plan...")
    results = execute_plan(steps)

    print("\n🧾 Generating Final Response...")
    final = generate_final_response(query, results)

    return final


# =========================
# 🧪 TEST
# =========================
if __name__ == "__main__":
    query = "My order 1234 is damaged, process refund"

    result = run_system(query)

    print("\n💀 FINAL OUTPUT:\n")
    print(result)