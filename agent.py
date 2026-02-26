"""
Autonomous AI Agent with Tool Use, Memory & Multi-Step Reasoning
Author: Sri Harshini Vemula
Description: LangChain-based agent with web search, Python REPL, calculator,
             and persistent memory. Demonstrates the agentic loop pattern:
             Thought → Action → Observation → Thought → Final Answer
"""

import os
import json
import logging
from datetime import datetime
from typing import Any, Optional

from langchain.agents import AgentExecutor, create_openai_tools_agent
from langchain.chat_models import ChatOpenAI
from langchain.memory import ConversationBufferWindowMemory
from langchain.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain.schema import SystemMessage
from langchain.tools import Tool, StructuredTool
from langchain.utilities import SerpAPIWrapper, WikipediaAPIWrapper
from langchain_experimental.tools import PythonREPLTool
from pydantic import BaseModel, Field

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────
# 1. Tool Definitions
# ─────────────────────────────────────────────

class CalculatorInput(BaseModel):
    expression: str = Field(description="A valid Python math expression, e.g. '(12 * 3.5) / 2'")


def safe_calculator(expression: str) -> str:
    """Evaluate a mathematical expression safely."""
    allowed = set("0123456789+-*/.() ")
    if not all(c in allowed for c in expression):
        return "Error: Expression contains invalid characters."
    try:
        result = eval(expression, {"__builtins__": {}})  # noqa: S307
        return f"Result: {result}"
    except Exception as e:
        return f"Calculation error: {e}"


class DateTimeInput(BaseModel):
    query: str = Field(description="Any date/time related query")


def get_datetime_info(query: str) -> str:
    """Return current date, time, day of week, and ISO week number."""
    now = datetime.now()
    return json.dumps({
        "current_datetime": now.strftime("%Y-%m-%d %H:%M:%S"),
        "day_of_week": now.strftime("%A"),
        "iso_week": now.isocalendar().week,
        "timezone": "Local system time",
    }, indent=2)


def build_tools() -> list:
    """Assemble the agent's toolkit."""
    tools = []

    # Web Search (requires SERPAPI_API_KEY)
    if os.getenv("SERPAPI_API_KEY"):
        search = SerpAPIWrapper()
        tools.append(Tool(
            name="web_search",
            func=search.run,
            description=(
                "Search the internet for current events, facts, prices, or any "
                "real-time information. Input should be a concise search query."
            ),
        ))

    # Wikipedia
    wiki = WikipediaAPIWrapper(top_k_results=2, doc_content_chars_max=1500)
    tools.append(Tool(
        name="wikipedia",
        func=wiki.run,
        description=(
            "Look up encyclopedic information about people, places, concepts, history, "
            "or science. Use for background knowledge, not real-time data."
        ),
    ))

    # Python REPL — for data analysis, string manipulation, logic
    tools.append(PythonREPLTool())

    # Calculator
    tools.append(StructuredTool.from_function(
        func=safe_calculator,
        name="calculator",
        description="Evaluate math expressions. Safer than Python REPL for arithmetic.",
        args_schema=CalculatorInput,
    ))

    # DateTime
    tools.append(StructuredTool.from_function(
        func=get_datetime_info,
        name="get_current_datetime",
        description="Get the current date, time, and day of week.",
        args_schema=DateTimeInput,
    ))

    logger.info(f"Loaded {len(tools)} tools: {[t.name for t in tools]}")
    return tools


# ─────────────────────────────────────────────
# 2. Memory
# ─────────────────────────────────────────────

def build_memory(window_k: int = 10) -> ConversationBufferWindowMemory:
    """
    Sliding window memory — keeps last k exchanges.
    Prevents context window overflow on long conversations.
    """
    return ConversationBufferWindowMemory(
        k=window_k,
        memory_key="chat_history",
        return_messages=True,
    )


# ─────────────────────────────────────────────
# 3. System Prompt
# ─────────────────────────────────────────────

SYSTEM_PROMPT = """You are a highly capable AI assistant built by Sri Harshini Vemula.

You have access to tools: web search, Wikipedia, a Python REPL, a calculator, and date/time lookup.

Guidelines:
- Think step by step before acting. Break complex tasks into subtasks.
- Choose the right tool for each step. Don't use Python REPL for simple math — use calculator.
- If a tool fails, try an alternative approach or explain what went wrong.
- When you have enough information, synthesize a clear, well-structured final answer.
- Cite sources when using web_search or wikipedia results.
- Be concise but thorough. Avoid unnecessary repetition.

Today's context: You are running in an autonomous agent loop capable of multi-step reasoning."""


# ─────────────────────────────────────────────
# 4. Agent Construction
# ─────────────────────────────────────────────

def build_agent(
    model: str = "gpt-4-turbo-preview",
    temperature: float = 0.1,
    verbose: bool = True,
    max_iterations: int = 10,
) -> AgentExecutor:
    """
    Build an OpenAI Tools agent with memory and a curated toolkit.

    Args:
        model: GPT model to use
        temperature: Low temp for reliable reasoning
        verbose: Print agent's thought process
        max_iterations: Safety cap on agentic loop
    """
    llm = ChatOpenAI(model=model, temperature=temperature)
    tools = build_tools()
    memory = build_memory()

    prompt = ChatPromptTemplate.from_messages([
        SystemMessage(content=SYSTEM_PROMPT),
        MessagesPlaceholder(variable_name="chat_history"),
        ("human", "{input}"),
        MessagesPlaceholder(variable_name="agent_scratchpad"),
    ])

    agent = create_openai_tools_agent(llm=llm, tools=tools, prompt=prompt)

    executor = AgentExecutor(
        agent=agent,
        tools=tools,
        memory=memory,
        verbose=verbose,
        max_iterations=max_iterations,
        handle_parsing_errors=True,
        return_intermediate_steps=False,
    )

    logger.info("Agent executor ready.")
    return executor


# ─────────────────────────────────────────────
# 5. Session Runner
# ─────────────────────────────────────────────

def run_session(agent: AgentExecutor, task: str) -> str:
    """Run a single task and return the agent's response."""
    print(f"\n{'='*65}")
    print(f"🧠 TASK: {task}")
    print("="*65)
    result = agent.invoke({"input": task})
    answer = result.get("output", "No output returned.")
    print(f"\n✅ FINAL ANSWER:\n{answer}\n")
    return answer


# ─────────────────────────────────────────────
# 6. Demo
# ─────────────────────────────────────────────

if __name__ == "__main__":
    agent = build_agent()

    demo_tasks = [
        "What is today's date and what day of the week is it?",
        "Calculate the compound interest on $10,000 at 7% annual rate for 5 years, compounded monthly.",
        "Briefly explain what RAG (Retrieval Augmented Generation) is and why it matters for LLMs.",
        "Write a Python function that checks if a string is a palindrome, then test it with 'racecar' and 'hello'.",
    ]

    print("\n🤖 Autonomous Agent Demo — Sri Harshini Vemula\n")

    # Run demos or enter interactive mode
    import sys
    if "--demo" in sys.argv:
        for task in demo_tasks:
            run_session(agent, task)
    else:
        print("Type your task (or 'quit' to exit):\n")
        while True:
            task = input("Task: ").strip()
            if task.lower() in ("quit", "exit", "q"):
                break
            if task:
                run_session(agent, task)
