import os
from dotenv import load_dotenv

from langchain_groq import ChatGroq
from langchain_core.tools import tool
from langchain_core.messages import HumanMessage

load_dotenv()

# 🔥 LLM
llm = ChatGroq(
    model="llama-3.1-8b-instant",
    temperature=0
)

# =========================
# 🛠️ DEFINE TOOLS (REAL WAY)
# =========================

@tool
def refund_tool(order_id: str) -> str:
    """Initiate refund for an order"""
    return f"✅ Refund initiated for order {order_id}"

@tool
def support_tool(issue: str) -> str:
    """Create support ticket"""
    return f"📩 Support ticket created for: {issue}"

@tool
def info_tool(query: str) -> str:
    """Provide general info"""
    return f"ℹ️ Info provided: {query}"

# =========================
# 🔗 BIND TOOLS TO LLM
# =========================

tools = [refund_tool, support_tool, info_tool]

llm_with_tools = llm.bind_tools(tools)

# =========================
# 🚀 AGENT EXECUTION
# =========================

def run_agent(user_query):
    # Step 1: LLM decides tool
    response = llm_with_tools.invoke([
        HumanMessage(content=user_query)
    ])

    # Step 2: Check if tool call exists
    if response.tool_calls:
        tool_call = response.tool_calls[0]

        tool_name = tool_call["name"]
        tool_args = tool_call["args"]

        # Step 3: Execute correct tool
        for tool in tools:
            if tool.name == tool_name:
                result = tool.invoke(tool_args)
                return result

    # Step 4: fallback (no tool used)
    return response.content


# =========================
# 🧪 TEST
# =========================

if __name__ == "__main__":
    query = "I want refund for order 9999"

    result = run_agent(query)

    print("\n💀 REAL AGENT OUTPUT:\n")
    print(result)