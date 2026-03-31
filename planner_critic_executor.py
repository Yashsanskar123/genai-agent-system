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
# 🧠 HELPER: JSON CLEANER
# =========================
def extract_json(raw_text):
    try:
        start = raw_text.find("{")
        end = raw_text.rfind("}") + 1
        return json.loads(raw_text[start:end])
    except:
        return None


# =========================
# 🧠 PLANNER
# =========================
def create_plan(query):
    prompt = f"""
You are a planning agent.

Break the task into steps using available tools.

Available tools:
- check_order
- refund_tool

STRICT RULES:
- Use ONLY these tools
- DO NOT invent new tools
- Input must be a STRING (order_id only)
- DO NOT use dict input
- DO NOT add extra fields

Return ONLY VALID JSON:

{{
  "steps": [
    {{"tool": "check_order", "input": "1234"}},
    {{"tool": "refund_tool", "input": "1234"}}
  ]
}}

Query:
{query}
"""

    response = planner_llm.invoke([HumanMessage(content=prompt)])
    raw = response.content.strip()

    print("\n🔍 RAW PLAN:\n", raw)

    parsed = extract_json(raw)

    if parsed and "steps" in parsed:
        return parsed
    return {"steps": []}


# =========================
# 🧪 CRITIC (STRICT VALIDATOR)
# =========================
def critique_plan(plan):
    prompt = f"""
You are a strict validator.

Validate this plan.

Rules:
- Only allowed tools: check_order, refund_tool
- Input must be string only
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
{plan}
"""

    response = critic_llm.invoke([HumanMessage(content=prompt)])
    raw = response.content.strip()

    print("\n🔍 RAW CRITIC:\n", raw)

    parsed = extract_json(raw)

    if parsed:
        return parsed

    return {"valid": False, "feedback": "Parsing failed"}


# =========================
# 🔁 PLAN REFINEMENT LOOP
# =========================
def refine_plan(query):
    current_query = query

    for i in range(3):
        print(f"\n🔁 Planning Attempt {i+1}")

        plan = create_plan(current_query)
        critique = critique_plan(plan)

        print("📋 Plan:", plan)
        print("🧪 Critic:", critique)

        if critique.get("valid"):
            return plan["steps"]

        # Feedback loop
        current_query = f"""
Original Query:
{query}

Previous Plan:
{plan}

Feedback:
{critique.get("feedback")}

Fix the plan strictly using correct format.
"""

    return []


# =========================
# ⚙️ EXECUTOR
# =========================
def execute_plan(steps):
    results = []

    for i, step in enumerate(steps):
        tool_name = step.get("tool")
        tool_input = step.get("input")

        print(f"\n⚙️ Step {i+1}: {tool_name}")

        if tool_name in tools:
            result = tools[tool_name].invoke(tool_input)
            print("📦", result)
            results.append(result)
        else:
            print("❌ Unknown tool")

    return results


# =========================
# 💀 FINAL RESPONSE
# =========================
def generate_response(query, results):
    prompt = f"""
You are a professional support assistant.

Use ONLY the tool results.
Do NOT assume anything extra.

Query:
{query}

Tool Results:
{results}

Generate a clear, professional response.
"""

    response = executor_llm.invoke([HumanMessage(content=prompt)])
    return response.content


# =========================
# 🚀 MAIN SYSTEM
# =========================
def run_system(query):
    steps = refine_plan(query)

    print("\n✅ FINAL PLAN:", steps)

    if not steps:
        return "❌ System failed to generate a valid plan"

    results = execute_plan(steps)

    final = generate_response(query, results)

    return final


# =========================
# 🧪 TEST
# =========================
if __name__ == "__main__":
    query = "My order 1234 is damaged, process refund"

    output = run_system(query)

    print("\n💀 FINAL OUTPUT:\n")
    print(output)