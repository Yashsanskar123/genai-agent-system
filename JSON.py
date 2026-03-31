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

# 🧠 SCHEMA (STRICT RULES)
class EmailResponse(BaseModel):
    category: Literal["Complaint", "Inquiry", "Feedback"]
    tone: Literal["Angry", "Neutral", "Happy"]
    reply: str = Field(min_length=5)

# 🔥 MAIN PROMPT
structured_prompt = ChatPromptTemplate.from_template(
    """
    You are a professional customer support assistant.

    Return STRICT JSON ONLY.

    Format:
    {
      "category": "Complaint | Inquiry | Feedback",
      "tone": "Angry | Neutral | Happy",
      "reply": "professional response"
    }

    Email:
    {email}
    """
)

# 🔥 FIX PROMPT (SELF HEAL)
fix_prompt = ChatPromptTemplate.from_template(
    """
    Fix this JSON to match schema:

    category: Complaint | Inquiry | Feedback
    tone: Angry | Neutral | Happy
    reply: non-empty string

    Return ONLY JSON.

    Bad Output:
    {bad_output}
    """
)

# 💀 VALIDATION + RETRY
def validate_and_fix(output):
    max_retries = 2
    raw = output.content

    for attempt in range(max_retries):
        try:
            data = json.loads(raw)
            validated = EmailResponse(**data)
            return validated.dict()

        except Exception as e:
            print(f"\n⚠️ Attempt {attempt+1} failed. Retrying...\n")

            raw = (fix_prompt | llm).invoke({
                "bad_output": raw
            }).content

    # FINAL FALLBACK
    return {
        "category": "Inquiry",
        "tone": "Neutral",
        "reply": "We will get back to you shortly."
    }

validator = RunnableLambda(validate_and_fix)

# ⚡ FINAL PIPELINE
pipeline = structured_prompt | llm | validator

# 🧪 TEST
if __name__ == "__main__":
    result = pipeline.invoke({
        "email": "Worst service ever, I want my money back right now!!!"
    })

    print("\n💀 FINAL OUTPUT:\n")
    print(result)
    