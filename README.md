# X Tech Post Reflection Agent

A small project for generating polished technology posts for X. The reflection
workflow uses LangGraph to draft a post, critique it, and revise it based on
feedback.

## Tech stack

- Python 3.12+
- LangGraph and LangChain
- OpenAI chat models through `langchain-openai`

## Setup

Install dependencies with [uv](https://docs.astral.sh/uv/):

```shell
uv sync
```

Create a `.env` file in the project root and add your OpenAI API key:

```dotenv
OPENAI_API_KEY=your-api-key
```

LangSmith tracing also requires a LangSmith API key. Create a personal access
token in [LangSmith Settings](https://smith.langchain.com/settings) under
**API Keys**, then add these lines to the same `.env` file:

```dotenv
LANGSMITH_TRACING=true
LANGSMITH_API_KEY=your-langsmith-api-key
```

Keep `.env` local. Git ignores it.

## Run

```shell
uv run reflection-agent
```

This prints the Mermaid and ASCII diagrams, runs the sample request through
the draft and critique loop using your OpenAI key, and prints the final model response.

## Code layout

- `src/reflection_agent/cli.py` is the command-line entry point.
- `src/reflection_agent/graph.py` defines conversation state, graph nodes, and the routing rule.
- `src/reflection_agent/models.py` defines the prompts and builds both chains with a shared chat model.
- `tests/` holds the test suite. Run it with `uv run python -m pytest`.
- `ARCHITECTURE.md` is the design for the next version. `AGENTS.md` holds the rules for coding agents.
