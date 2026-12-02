
import os
from groq import Groq
from dotenv import load_dotenv

load_dotenv()

api_key = os.getenv("GROQ_API_KEY")

if not api_key:
    raise ValueError("GROQ_API_KEY is missing in .env file")

client = Groq(api_key=api_key)


def generate_answer(question, context):

    prompt = f"""
You are an AI assistant for PDF notes.

Answer the question using only the given context.

If the answer is not available in the context,
say that it is not available in the uploaded notes.

Context:
{context}

Question:
{question}

Answer:
"""

    response = client.chat.completions.create(
        model="openai/gpt-oss-120b",
        messages=[
            {
                "role": "user",
                "content": prompt
            }
        ],
        temperature=0.2
    )

    return response.choices[0].message.content

