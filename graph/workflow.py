"""Build and compile the DIALECT debate graph.

    START
      │
    topic_analyzer
      │
    argument_analyzer
      │
    ┌─ summarize (conditional) ─┐
    │                            ▼
    └──────────────────────► opponent
                               │
                             critic
                               │
              ┌─ opponent_revision (conditional, once) ─┐
              │                                          ▼
              └───────────────────────────────► response_generator
                                                         │
                                                       judge
                                                         │
                                                        END
"""

from __future__ import annotations

from typing import Any

from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END, START, StateGraph

from config import Settings
from core.llm import LLMClient
from graph.nodes import GraphNodes
from graph.routing import route_after_argument, route_after_critic
from graph.state import DebateState


def build_graph(
    client: LLMClient,
    settings: Settings,
    checkpointer: SqliteSaver | None = None,
) -> Any:
    nodes = GraphNodes(client, settings)
    builder = StateGraph(DebateState)

    builder.add_node("topic_analyzer", nodes.topic_analyzer)
    builder.add_node("argument_analyzer", nodes.argument_analyzer)
    builder.add_node("summarize", nodes.summarize)
    builder.add_node("opponent", nodes.opponent_node)
    builder.add_node("critic", nodes.critic_node)
    builder.add_node("opponent_revision", nodes.opponent_revision)
    builder.add_node("response_generator", nodes.response_generator)
    builder.add_node("judge", nodes.judge_node)

    builder.add_edge(START, "topic_analyzer")
    builder.add_edge("topic_analyzer", "argument_analyzer")
    builder.add_conditional_edges(
        "argument_analyzer",
        lambda state: route_after_argument(state, settings),
        {"summarize": "summarize", "opponent": "opponent"},
    )
    builder.add_edge("summarize", "opponent")
    builder.add_edge("opponent", "critic")
    builder.add_conditional_edges(
        "critic",
        route_after_critic,
        {
            "opponent_revision": "opponent_revision",
            "response_generator": "response_generator",
        },
    )
    builder.add_edge("opponent_revision", "response_generator")
    builder.add_edge("response_generator", "judge")
    builder.add_edge("judge", END)

    return builder.compile(checkpointer=checkpointer)
