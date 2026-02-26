# 🤖 Autonomous AI Agent — Tool Use, Memory & Multi-Step Reasoning

> **Author:** Sri Harshini Vemula | Software Engineer @ Palantir  
> **Stack:** LangChain · OpenAI GPT-4 · SerpAPI · Python REPL · Sliding Window Memory

A production-pattern autonomous agent implementing the ReAct loop (Reason + Act). The agent dynamically selects tools, retains conversation history, and handles multi-step tasks requiring chained reasoning.

---

## 🧠 Agentic Loop

```
User Task
    │
    ▼
┌───────────────────────────────────┐
│           AGENT LOOP              │
│                                   │
│  Thought: What do I need to do?   │
│       │                           │
│       ▼                           │
│  Action: Select tool + input      │
│       │                           │
│       ▼                           │
│  Observation: Tool output         │
│       │                           │
│       └──► Repeat if needed       │
│                                   │
│  Final Answer: Synthesized reply  │
└───────────────────────────────────┘
```

---

## 🛠️ Tools Available

| Tool | Purpose |
|---|---|
| `web_search` | Real-time internet search via SerpAPI |
| `wikipedia` | Encyclopedic knowledge lookup |
| `python_repl` | Execute Python code for data manipulation |
| `calculator` | Safe arithmetic expression evaluator |
| `get_current_datetime` | Current date/time/week info |

---

## ✨ Features

- **Multi-step reasoning** — Chains tool calls to solve complex tasks
- **Sliding window memory** — Retains last 10 exchanges, prevents context overflow
- **Tool fallback** — Gracefully handles tool failures and retries
- **Max iteration guard** — Caps agentic loop at 10 steps to prevent runaway calls
- **GPT-4 Turbo** — Fast, reliable reasoning backbone

---

## 🚀 Quickstart

```bash
# 1. Clone & install
git clone https://github.com/shvemula09/autonomous-ai-agent
cd autonomous-ai-agent
pip install -r requirements.txt

# 2. Set API keys
export OPENAI_API_KEY=sk-...
export SERPAPI_API_KEY=...   # optional — enables web search

# 3. Run interactive mode
python agent.py

# 4. Run built-in demos
python agent.py --demo
```

---

## 💡 Example Tasks

```
Task: "Research the latest LLM benchmarks and summarize the top 3 models."
→ Agent: web_search → parse results → synthesize summary

Task: "Calculate how long it would take to pay off $25,000 at 18% APR paying $500/month."
→ Agent: calculator → multi-step math → clear explanation

Task: "Write and test a Python function that finds prime numbers up to N."
→ Agent: python_repl → run code → return output + explanation
```

---

## 📦 Requirements

```
langchain>=0.1.0
langchain-openai
langchain-experimental
google-search-results   # SerpAPI
wikipedia
pydantic>=2.0
```

---

## 📁 Project Structure

```
autonomous-ai-agent/
├── agent.py              # Core agent + tools + memory
├── tools/
│   ├── custom_tools.py   # Extend with your own tools
│   └── tool_registry.py  # Dynamic tool loading
├── memory/
│   └── persistent.py     # Redis-backed long-term memory (optional)
└── README.md
```

---

## 🔧 Extending the Agent

Add a custom tool in under 10 lines:

```python
from langchain.tools import StructuredTool
from pydantic import BaseModel, Field

class MyToolInput(BaseModel):
    query: str = Field(description="What to look up")

def my_tool_fn(query: str) -> str:
    return f"Result for: {query}"

my_tool = StructuredTool.from_function(
    func=my_tool_fn,
    name="my_tool",
    description="Does something useful",
    args_schema=MyToolInput,
)
```
