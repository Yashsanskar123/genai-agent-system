import os
import json
from dotenv import load_dotenv

from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnableLambda

from pydantic import BaseModel, Field, ValidationError
from typing import Literal

load_dotenv()

# 🔥 LLM
llm = ChatGroq(
    model="llama-3.1-8b-instant",
    temperature=0
)

# =========================
# 🛠️ TOOLS (STEP 1)
# =========================

def refund_tool(order_id: str):
    return f"✅ Refund initiated for order {order_id}"

def support_tool(issue: str):
    return f"📩 Support ticket created for: {issue}"

def info_tool(query: str):
    return f"ℹ️ Info provided for: {query}"

# =========================
# 🧠 DECISION PROMPT (STEP 2)
# =========================

decision_prompt = ChatPromptTemplate.from_template(
    """
    You are an AI support agent.

    Decide which action to take:

    Options:
    - refund
    - support
    - info

    Return EXACT format:

    action: <refund/support/info>
    input: <important part from query>

    User Query:
    {query}
    """
)

# =========================
# 🧾 PARSER (STEP 3)
# =========================

def parse_decision(output):
    text = output.content.lower()

    action = None
    input_data = None

    for line in text.split("\n"):
        if "action:" in line:
            action = line.split("action:")[1].strip()
        if "input:" in line:
            input_data = line.split("input:")[1].strip()

    return {
        "action": action,
        "input": input_data
    }

decision_parser = RunnableLambda(parse_decision)

# =========================
# ⚡ DECISION CHAIN (STEP 4)
# =========================

decision_chain = decision_prompt | llm | decision_parser

# =========================
# 🔧 TOOL EXECUTOR (STEP 5)
# =========================

def execute_tool(data):
    action = data["action"]
    input_data = data["input"]

    if action == "refund":
        return refund_tool(input_data)

    elif action == "support":
        return support_tool(input_data)

    elif action == "info":
        return info_tool(input_data)

    else:
        return "❌ Unknown action"

tool_executor = RunnableLambda(execute_tool)

# =========================
# 🚀 FINAL AGENT (STEP 6)
# =========================

agent = decision_chain | tool_executor

# =========================
# 🧪 TEST (STEP 7)
# =========================

if __name__ == "__main__":
    result = agent.invoke({
        "query": "I want refund for order 5678"
    })

    print("\n💀 AGENT OUTPUT:\n")
    print(result)