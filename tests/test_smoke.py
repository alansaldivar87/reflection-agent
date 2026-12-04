from reflection_agent.graph import GENERATE, REFLECT, build_graph


def test_graph_compiles_without_credentials() -> None:
    """Building and drawing the graph must not create a model client."""
    diagram = build_graph().compile().get_graph().draw_mermaid()

    assert GENERATE in diagram
    assert REFLECT in diagram
