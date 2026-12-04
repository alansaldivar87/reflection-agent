import sys

from langchain_core.messages import HumanMessage
from openai import APIConnectionError, APITimeoutError

from reflection_agent.graph import GENERATE, REFLECT, build_graph


def main() -> None:
    graph = build_graph().compile()
    diagram = graph.get_graph()
    print(diagram.draw_mermaid())
    print(diagram.draw_ascii())

    prompt = input("What would you like the agent to write? ").strip()
    request = HumanMessage(content=prompt)
    print("Drafting the X post...", file=sys.stderr, flush=True)
    final_draft = None
    try:
        for update in graph.stream({"messages": [request]}, stream_mode="updates"):
            if GENERATE in update:
                final_draft = update[GENERATE]["messages"][-1]
                print(f"\nDraft:\n{final_draft.text}", file=sys.stderr, flush=True)
            elif REFLECT in update:
                critique = update[REFLECT]["messages"][-1]
                print(f"\nCritique:\n{critique.text}", file=sys.stderr, flush=True)
    except APITimeoutError:
        raise SystemExit("An OpenAI request timed out. Run the agent again.") from None
    except APIConnectionError:
        raise SystemExit(
            "Could not connect to OpenAI. Check your network and try again."
        ) from None

    if final_draft is None:
        raise SystemExit("The agent finished without producing a draft.")
    print(final_draft.text)


if __name__ == "__main__":
    main()
