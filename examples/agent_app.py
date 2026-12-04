"""A small support agent, used to demo `flowcast scan` and `flowcast calibrate`.

    flowcast scan examples/agent_app.py -o workflow.yaml
"""
import asyncio

import requests
from openai import AsyncOpenAI

client = AsyncOpenAI()
MODEL = "gpt-4o-mini"
CLASSIFY_PROMPT = "Classify the customer's message as billing, bug or other. Reply with one word.\n\nMessage: {msg}"
TOOLS = ["search_docs", "lookup_order", "refund_check"]


async def classify(msg: str) -> str:
    r = await client.chat.completions.create(
        model=MODEL,
        max_tokens=10,
        messages=[{"role": "user", "content": CLASSIFY_PROMPT.format(msg=msg)}],
    )
    return r.choices[0].message.content


def fetch_account(user_id: str) -> dict:
    return requests.get(f"https://crm.internal/users/{user_id}", timeout=5).json()


async def answer(msg: str, ctx: dict) -> str:
    r = await client.chat.completions.create(
        model="gpt-4o",
        messages=[
            {"role": "system", "content": "You are a careful support agent. Use the account context to answer."},
            {"role": "user", "content": f"Context: {ctx}\n\nQuestion: {msg}"},
        ],
    )
    return r.choices[0].message.content


async def agent_loop(msg: str) -> str:
    notes = []
    for tool in TOOLS:
        notes.append(requests.post("https://tools.internal/run", json={"tool": tool, "q": msg}).text)
        r = await client.chat.completions.create(
            model="gpt-4o",
            max_tokens=200,
            messages=[{"role": "user", "content": f"Decide whether {tool} output is enough: {notes[-1]}"}],
        )
        if "done" in r.choices[0].message.content:
            break
    return "\n".join(notes)


async def handle(msg: str, user_id: str) -> str:
    intent, account = await asyncio.gather(classify(msg), asyncio.to_thread(fetch_account, user_id))
    if intent == "bug":
        return await agent_loop(msg)
    return await answer(msg, account)
