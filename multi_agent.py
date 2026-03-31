import os
from dotenv import load_dotenv

from langchain_groq import ChatGroq
from langchain_core.tools import tool
from langchain_core.messages import HumanMessage, AIMessage

# =========================
# 🔐 LOAD ENV
# =========================
load_dotenv()

# =========================
# 🔥 LLM
# =========================
llm = ChatGroq(
    model="llama-3.1-8b-instant",
    temperature=0
)

# =========================
# 🛠️ TOOLS
# =========================

@tool
def check_order(order_id: str) -> str:
    """Check order status BEFORE any action"""
    return f"Order {order_id} is marked as DAMAGED"

@tool
def refund_tool(order_id: str) -> str:
    """Process refund ONLY after order is confirmed damaged"""
    return f"Refund processed for order {order_id}"

tools = [check_order, refund_tool]
llm_with_tools = llm.bind_tools(tools)

# =========================
# 🚀 AGENT LOOP (FINAL)
# =========================

def run_agent(query):
    system_instruction = """
You are an intelligent customer support agent.

STRICT RULES:
- You MUST use tools
- NEVER repeat the same tool unnecessarily
- NEVER skip steps

WORKFLOW:
1. First call check_order
2. Then call refund_tool
3. Then give final answer (no tool call)
"""

    messages = [
        HumanMessage(content=system_instruction),
        HumanMessage(content=f"User Query: {query}")
    ]

    # 🔥 STATE
    check_done = False
    refund_done = False

    for step in range(6):
        print(f"\n🧠 Step {step+1}")

        response = llm_with_tools.invoke(messages)

        # =========================
        # 🔧 TOOL CALL
        # =========================
        if response.tool_calls:
            tool_call = response.tool_calls[0]

            tool_name = tool_call["name"]
            tool_args = tool_call["args"]

            # 🚨 PREVENT LOOP
            if tool_name == "check_order" and check_done:
                print("⚠️ Already checked → forcing refund")

                messages.append(HumanMessage(content="""
Order already checked.
Now call refund_tool.
DO NOT call check_order again.
"""))
                continue

            print(f"🔧 Calling tool: {tool_name}")

            for tool in tools:
                if tool.name == tool_name:
                    result = tool.invoke(tool_args)

                    print(f"📦 Tool result: {result}")

                    # Update state
                    if tool_name == "check_order":
                        check_done = True

                    if tool_name == "refund_tool":
                        refund_done = True

                    # Add to memory
                    messages.append(response)
                    messages.append(AIMessage(content=result))

        # =========================
        # 🧠 NO TOOL RESPONSE
        # =========================
        else:
            # 🔥 FORCE FLOW
            if not check_done:
                print("⚠️ Must check order first")

                messages.append(HumanMessage(content="""
You have NOT checked the order.
Call check_order now.
"""))
                continue

            if check_done and not refund_done:
                print("⚠️ Must process refund")

                messages.append(HumanMessage(content="""
Order is damaged.
Now call refund_tool.
Do NOT answer yet.
"""))
                continue

            # =========================
            # ✅ FINAL RESPONSE (FIXED)
            # =========================
            final_answer = response.content.strip()

            if not final_answer or final_answer == ".":
                print("⚠️ Forcing final response...")

                messages.append(HumanMessage(content="""
All actions are completed.

Provide a proper final response to the user summarizing:
- order status
- refund status

DO NOT call any tool.
"""))

                final_response = llm.invoke(messages)
                return final_response.content.strip()

            print("\n💀 FINAL ANSWER:\n")
            return final_answer

    return "❌ Max steps reached"


# =========================
# 🧪 TEST
# =========================

if __name__ == "__main__":
    query = "My order 1234 is damaged, process refund"

    result = run_agent(query)

    print("\n📢 RESULT:\n")
    print(result)