import os
from dotenv import load_dotenv

from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnableParallel, RunnableLambda


# ---------------- SAFE PARSER ----------------
def safe_parse(result):
    try:
        return {
            "category": result["category"].content.strip(),
            "tone": result["tone"].content.strip(),
            "reply": result["reply"].content.strip()
        }
    except Exception:
        return {
            "category": "Unknown",
            "tone": "Unknown",
            "reply": "Sorry, something went wrong."
        }


safe_parser = RunnableLambda(safe_parse)

# ---------------- ENV ----------------
load_dotenv()

llm = ChatGroq(
    model="llama-3.1-8b-instant",
    temperature=0,
    api_key=os.getenv("GROQ_API_KEY")  # IMPORTANT
)

# ---------------- CHAINS ----------------
category_prompt = ChatPromptTemplate.from_template(
    "Classify the email into complaint / inquiry / feedback:\n{email}"
)

tone_prompt = ChatPromptTemplate.from_template(
    "Detect tone (angry / neutral / happy):\n{email}"
)

reply_prompt = ChatPromptTemplate.from_template(
    "Write a professional customer support reply:\n{email}"
)

category_chain = category_prompt | llm
tone_chain = tone_prompt | llm
reply_chain = reply_prompt | llm

# ---------------- PARALLEL ----------------
parallel_chain = RunnableParallel({
    "category": category_chain,
    "tone": tone_chain,
    "reply": reply_chain
})

# ---------------- FINAL PIPELINE ----------------
pipeline = parallel_chain | safe_parser

# ---------------- RUN ----------------
final_output = pipeline.invoke({
    "email": "I received a damaged product and want refund now"
})

print("✅ Final Output:", final_output)